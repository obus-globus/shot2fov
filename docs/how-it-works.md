# How shot2fov works

Minecraft worlds are built from axis-aligned blocks. The straight edges in a screenshot therefore
run along three world directions, and the edges of each direction meet in one vanishing point. Where
those three points lie depends on three numbers only: the camera's yaw, its pitch and the focal
length, because Minecraft's camera looks through the middle of the picture and does not roll, but
for view bobbing, which rolls it by a fraction of a degree while the player walks.

1. **Find the edges.** Line segments are detected roughly (LSD on a reduced copy with raised
   local contrast; with `--detector elsed` or `both`, ELSED on the picture at its own size, see
   [Which edge detector](accuracy.md#which-edge-detector)).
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
   not blocks count little. The fit that the lines agree with best is the answer. That fit is tried
   once more with a roll of up to 3° and keeps it if the lines fit clearly better (walking frames
   with view bobbing were 0.5° to 3° off without it), unless the view is steeper than 60°, where
   roll and yaw turn the picture alike.
7. **Range.** The fitted value plus and minus 2.5 standard errors, widened by what leaving out the
   five most influential lines on either side would do, and by every other FOV that fewer than five
   lines speak against. This range, wider than 4° or with fewer than two block directions of at
   least three lines, means not determined; and it is what the probability is made from (its two
   halves set the two sides of a split normal). The "truth in range" columns in [accuracy.md](accuracy.md) are about it.

## Cubes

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

Speed, in CPU time on one core of a busy shared machine: 2 to 4.5 seconds for most screenshots and
video frames, with or without cubes. Pictures with many patches of the target colour take longer,
because each is tried as a cube (20 seconds for the slowest of 63 test pictures).

## Block grid

Looking straight along the blocks, what is left is that a block is square: a floor tile is as deep as
it is wide. Seen head-on at pitch 0, a floor seam at depth Z is drawn v = f h / Z below the horizon
(h is the eye's height above the floor), one block across is f / Z = v / h pixels wide whatever the
FOV, and the next seam is at f h / (Z + 1). So the width of a block gives h, and with it the depth
of a block gives f. The same holds for a ceiling and the two side walls, and in general for any
plane that contains the view direction (metric rectification of a plane with known squares). This
is `tiles.py`, tried only when the lines and cubes leave a picture undetermined.

1. **Pose.** Yaw and pitch are fitted to the lines for a trial focal length, starting from straight
   along a block axis. Near head-on the point the lines run into hardly depends on the focal length.
2. **Planes.** The wedges below, above, left and right of that point are taken to be the floor, the
   ceiling and the side walls. Each is put at distance 1 in front of the camera: then every picture
   point has a position on the plane, and a block is 1 / distance long.
3. **Self-similarity.** A block's texture repeats every block, so the picture of a plane, shifted by
   one block along the plane and projected back, matches itself. For a range of shifts across (one
   direction) and in depth (the other), the share of point pairs whose brightness agrees is
   measured, after taking out lighting (local mean and contrast). Its peaks are the periods of the
   texture: one block, two, three, and parts of a block that look alike (brick rows, plank boards).
4. **Which peak is the block.** Minecraft textures are 16 texels to a block. Where the edges inside
   the plane fall in a grid of a sixteenth of a trial block (summed as phasors), the trial is one
   block or a half or quarter of it; two blocks put every other texel edge in opposite phase and the
   sum cancels. Of the strongest peak that lines up with the texels, the block is the largest
   doubling that still does.
5. **Fit.** Across, the block does not depend on the focal length and gives the plane's distance.
   In depth it does: the focal length is scaled by the ratio of the two until a block is as deep
   as it is wide, refitting yaw and pitch each time.
6. **Check.** A plane counts if its block was found without doubling twice and, alone, if each of
   four parts of it shows the same peaks. Planes that disagree beyond their errors make the
   picture not determined; otherwise they are averaged. The range assumes each plane is known to
   0.45 % in focal length, which is what the floors, ceilings and walls of the test pictures
   showed (0.3 % typically, 1.1 % at worst), not what the scatter between parts of a plane would
   claim (ten times less). The error is shared by all parts of a plane and repeats for the same
   pose and FOV with and without the HUD, so it lies in how that view is drawn, not in noise; a
   floor and a ceiling were often off in opposite directions, and averaging them helps.

The plane distances come out too: the floor's is the eye height, 1.62 blocks standing. On a busy
machine the block grid took 1.7 s per undetermined picture in the median, 9 s at the 90th
percentile and 16 s at most (four planes with much floor and wall).

## Cropped, resized and stretched pictures (`--hud`)

The fit takes the middle of the picture as the optical axis and its height as the window's. A crop
breaks both: the axis moves off the middle, and the FOV is the angle over the whole window, not over
what is left of it. The HUD says where the window was, because the game draws it by rules:

- **The crosshair** is drawn at the middle of the window, inverting what is behind it.
- **The hotbar** is 182 by 22 GUI pixels, centred at the bottom. A GUI pixel is a whole number of
  screen pixels (the GUI scale) and square.

`hud.py` finds the hotbar by its frame (a template of the opaque frame, with the box of the selected
slot over whichever slot fits best), roughly at every size, and with GUI pixels up to a third taller
or shorter if nothing square fits; then it fits the position and the size of a GUI pixel across and
down to a fraction of a pixel. It finds the crosshair as a plus of 9 GUI pixels whose four arms and
middle each have, on average, the inverted colour of the ground on both sides, and that stops at its
ends; with the hotbar found, only in the strip straight above its middle. Without the hotbar it is
looked for everywhere, at whole GUI scales only, and must pass every test more closely: grass
against the sky and brick walls otherwise made crosshairs of their own. A crosshair on the edge
between two kinds of ground (stone against the sky) is missed.

From them:

- **The optical axis**: across from the hotbar's middle, down from the crosshair. Neither is exactly
  on the axis: the game rounds the window to whole GUI pixels before placing them, which puts the
  hotbar's middle within half a GUI pixel of it, and the crosshair half a GUI pixel below it (1.8.9,
  1.12.2) or above it (1.20.1, 1.21.11, 26.4) for common window sizes. The fit is sensitive to that
  half pixel: a cropped picture measured about the crosshair as found came out 0.15 degrees off
  (median), against 0.025 degrees about the true axis.
- **Which version**: from 1.20.2 on, the box around the selected slot is 23 GUI pixels tall and
  covers the hotbar's black bottom row with grey; and only in newer versions can the crosshair sit
  left of the hotbar's middle. Either says "newer". Otherwise (1.8.9 to 1.20.1 look alike) both
  axes are tried and the one whose lines fit better (the larger share of edge length that fits)
  is taken.
- **The window height**: the window reaches as far on both sides of the axis, so twice the distance
  from the axis to the uncut edge. Exact when the top or the bottom was left alone; when both were
  cut, it is the smallest window that holds the picture, and too small.
- **A resize**: a GUI pixel that is not a whole number of pixels. The factor is only known up to the
  GUI scale: a GUI pixel of 2.25 pixels is scale 3 at 0.75 or scale 2 at 1.125, and the rule for the
  "auto" scale (the largest that leaves 320 by 240 GUI pixels) often allows both. A uniform resize
  changes nothing for the FOV.
- **A stretch**: GUI pixels that are not square. The picture is resampled to square pixels first.

The estimate (lines, cubes and the block grid alike) is then made about that axis and with that
height (`estimate(..., centre=, height=)`; `hud.estimate_about` does all of it). Its range spans the
ranges at both versions' axes, each widened by what moving the axis by its own rounding error (0.3
GUI pixels across and down, the window height moving with it) does to the FOV, so that it holds the
axis's uncertainty as well as the lines'. That takes three to five estimates instead of one. Where
the axis is within 1.5 GUI pixels of the middle and the pixels are square to 0.5 %, nothing is
changed, so a picture straight from the game gives exactly the answer it gives without `--hud`.


## Probabilities and combining

Every answer becomes a likelihood over the effective FOV: a split normal whose two sides come from
the range above, mixed with 1 % spread evenly over 20 to 140 for answers that are far off (two cubes
behind each other, say). One picture is reported as the most likely value and the interval holding
95 % of it, and as setting-and-effect pairs: whole settings from 30 to 110 times each effect's factor,
with "no effect" given half the prior and the six effects a twelfth each.

Several pictures of one player (a video, or `--combine`) share the setting but not necessarily the
effect. They also share the set of effects they show, one to three of them: one effect with the
single-picture prior, two or three less likely (60, 30 and 10 % by size). Within the set each picture
has any of its effects, equally likely, so a set needs as many effects as the pictures call for and
no more. The prior sits on the set, not on every picture: put on every picture, as at first, 13
frames of one sprint made "no effect" 6^13 times likelier than sprinting, and a clip sprinted
throughout came out as the nearest whole setting without effect at 100 %. For every setting the
likelihood is summed over the sets and over a shift shared by all pictures (below); the best setting
and set then tell which effect each picture most likely had. The pictures' answers divided by their
effect's factor are combined into
"measured as": their likelihoods multiplied, then widened by a fifth of one picture's standard error,
the part of the error that frames of one video share (the same scene, the same encoder). Without that
widening, 40 frames of a 1 Mbit/s video gave 95 % intervals that missed the truth for one recording
in six.

## What it cannot tell


- **Looking straight along the blocks.** With yaw a multiple of 90° and pitch near 0, or straight up
  or down, two of the three vanishing points are infinitely far away and the edges carry no
  information about the focal length. Only a whole cube with a side face showing, or a floor,
  ceiling or side wall whose block grid shows, helps there. Straight up or down, the floor or
  ceiling faces the camera and its blocks are all the same size: nothing helps. From 3° to 12° off,
  91 % got an answer from the lines; from 25° on, 97 %. Turning the camera by five or ten degrees
  before taking the screenshot is enough. The tables under [Angles](accuracy.md#angles) show where
  it starts to work.
- **Scenes with few straight block edges**: open water, sky, a view that is all floor, the inside
  of an aim-trainer room with plain walls. Compressed, moving video frames also do worse: at 1 Mbit/s
  60 % got an answer, see [Video frames and bitrate](accuracy.md#video-frames-and-bitrate).
- **Edges that are not along the block grid**: maps, item frames, a large tilted overlay. The
  ordinary HUD (hotbar, chat, scoreboard) is level and upright and is dropped in step 5; the hand is
  masked. Anything else that covers much of the picture should be masked with `--mask`.
- **Cubes that are not what they look like.** Two cubes directly behind each other look exactly like
  one longer box, and a head-on box of two blocks looks exactly like one cube at a wider FOV (one
  test picture: 56.5° for a true 30°, with a narrow range). A cube must also be lined up with the
  world's axes; a block on a turned armor stand is not. A cube seen square-on, with only its front
  face, says nothing.
- **Third-person views, a camera rolled by more than 3 degrees** (a mod, a replay), and pictures that were
  cropped without the crosshair left in them: the method takes the middle of the picture, or with
  `--hud` the crosshair, as the optical axis. A picture cut at both top and bottom has its axis
  right with `--hud`, but not the window's height (see above).
- **FOV changes the effect list does not know.** In current versions the FOV follows the player's
  movement speed attribute, so armour or server plugins that change it change the FOV by their own
  factor, and the "FOV Effects" slider scales every effect's factor towards 1. Single pictures are
  measured right; combined pictures then get a setting and effects that explain them badly. On two
  videos with such frames, two clusters (86 and 90, 80 and 82) were measured cleanly and combined
  into a setting that fits neither.
