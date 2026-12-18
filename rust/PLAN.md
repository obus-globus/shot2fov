# shot2fov in Rust: measurements and plan

Should shot2fov be rewritten in Rust, and how much faster would it get? This directory holds the
Rust kernels for the hot stages (`kernels/`), the benchmarks and checks (`bench/`), and this plan.
Everything below marked *measured* was run on the inputs and machine described under
[Method](#method); everything marked *estimate* or *extrapolation* was not.

The hybrid is now implemented: `src/shot2fov/kernels.py` chooses the backend, and
[Implementation](#implementation) has its verification on every ground-truth picture. The sections
from Recommendation to Risks are the plan as it was written from the prototypes; the scripts that
measured those (`bench/hybrid.py`, `e2e.py`, `identity.py`, `lines_exact.py`, `hybrid_profile.py`,
which ran master's source with the kernel calls swapped in) are in the commit that added this
directory, and their outputs in `results/`.

## Implementation

Step 1 is the default and step 2 an option, on top of master with the block-grid fallback
(`tiles.py`):

- `rust/kernels` is the extension `shot2fov_kernels`, built by maturin as an abi3 wheel (Python
  3.12+); `uv sync --extra rust` builds and installs it (`[project.optional-dependencies] rust` with
  a path source). A plain `uv sync` needs no Rust and leaves it out (checked in a fresh copy without
  cargo on the PATH). It is compiled with `target-cpu=native` on x86-64 (`kernels/.cargo/config.toml`):
  a build for this machine only, which does not change any result.
- `src/shot2fov/kernels.py` chooses the backend: `exact` when the extension imports, else `python`;
  `SHOT2FOV_KERNELS=python|exact|fast` forces one. `lines.refine`, the coarse search in `from_lines`,
  the two line fits and the two cube fit stages call it; with `python` they run master's code
  unchanged. `tiles.py` stays Python in every backend.

**Verification** (`bench/verify.py`, `bench/summarise_verify.py`, outputs in `results/hybrid/`): every
ground-truth picture with all three backends, 3 worker processes.

```
exact against python, every Result field (cube edges as arrays):
  screenshot sets (all of them)        1302 of 1302 bit-identical
  versions (all of them)                504 of  504 bit-identical
  tools/summarise.py, tools/eval_combine.py on the eval rows: byte-identical output
  video, 60 frames, --workers 3, --json: byte-identical JSON

CPU per picture (process time around estimate())   sum s   median s   x sum   x median
  python                                            7708     3.24       1.0      1.0
  exact                                             3107     1.24       2.5      2.6
  fast                                              1769     0.45       4.4      7.3
video, 60 frames, --workers 3 (wall / CPU)       python 102.5 / 256 s, exact 50.2 / 122 s, fast 29.1 / 69 s
```

The sums gain less than the medians because `tiles.py`, tried on every picture the lines and cubes
leave undetermined, is Python: in `fast` it is most of what remains on those pictures.

**The fast backend against Python**, all 1806 pictures (`results/hybrid/verify_summary.txt`):

- determined changed on 1 (`res_fov070_1024x768_030`: undetermined 62.14 to 70.29 in Python,
  determined 69.68 to 70.29 in `fast`, truth 70); source changed on none; lines used per axis on 11;
- answered 1539 in Python, 1540 in `fast`; truth in range 1529 and 1530, and on no picture did it go
  from inside to outside or back;
- where both answered: |d fov| at most 0.01 degrees (more than 1e-6 on 5 pictures), |d low| at most
  0.012, |d high| at most 0.41 (more than 0.01 on 4 pictures, all inside the truth either way);
- `tools/summarise.py`: 5 cells in 3 rows differ in the last digit (a p90 of 0.15 against 0.14, one
  answered share 93 % against 94 %); `tools/eval_combine.py` (single pictures): setting right 77.0 %
  against 77.1 %, everything else equal;
- the video: one frame's range end 70.344 against 70.372 (a start of the Rust TRF stopped at a
  worse point, cost 323 against 302, and became a rival FOV); the combined answer is equal.

Is `fast` safe as the default? On accuracy, yes as far as these sets go: no picture lost its answer or
its truth-in-range, one gained an answer, and the summary tables move in the last digit. Against it:
it is not bit-identical, so every number in docs/accuracy.md would be re-measured with it, and its
differences come from where scipy's and the Rust TRF's paths split on ill-conditioned fits (one of 16
starts, or a cube fit cut off by max_nfev), so they are not bounded by a tolerance one can state in
advance. Making it the default is a decision to re-baseline, not a free speed-up.

**Stable argsort in the coarse search** (`bench/stable_check.py`, `results/hybrid/stable_check.txt`):
not adopted, because it changes results. On 326 of the 1806 pictures the coarse grid has exact ties
that numpy's default argsort orders differently from a stable one, at 1709 FOVs in all; estimated
again with a stable argsort, 81 of those 326 pictures give another Result: 70 only in the profile,
11 also in yaw, pitch, score, per-axis counts, roll or the FOV (by at most 3e-6 degrees where
determined); no determined or source changed. The order numpy gives ties is an implementation
detail of its sort, so master's results depend on it; switching would be a deliberate re-baseline
(tiny, by these numbers), and the `exact` backend then has to switch with it (`kernels.profile`).

## Recommendation

Go hybrid, in two steps, and do not do a full rewrite.

1. **Bit-identical Rust kernels behind PyO3** for line refine, the line search, and the residuals
   and Jacobians of both least-squares fits (lines and cubes). Python keeps everything else,
   scipy's optimiser included. *Measured*: 2.9x less CPU over the 24 test pictures (median picture
   3.06 s -> 1.14 s), and every field of every result bit-identical to master on 74 of 74 pictures
   (`bench/identity.py`).
2. **Tolerance-level kernels**: a vectorised score for the line search and scipy's TRF ported to
   Rust, for lines and cubes. *Measured*: 8.2x over the 24 pictures (median picture 0.41 s). On 74
   pictures, the whole pipeline: no change of determined or source, and where master has an answer
   the value moved by at most 1.1e-7 degrees and the range ends by at most 2.1e-7. Gate this step on
   the full ground-truth evaluation.

A full rewrite would also have to replace OpenCV (LSD, CLAHE, blur, colour conversions, contours,
fill, distance transform, video decoding). Those calls are 1 % of master's CPU time and roughly 10 %
of the fastest hybrid's, and they are already compiled code, so replacing them buys little speed;
it cannot be bit-identical, and the one pure-Rust LSD tried changed which lines are found enough to
flip 2 of 24 decisions. Its benefit would be a single binary without Python, at about three times
the work.

## Method

- **Inputs** (`bench/common.py`): 20 screenshots drawn with a fixed seed from the test sets of
  docs/accuracy.md (fov030/070/110, the yaw-pitch grid, three window sizes, sprinting, two
  cube_room and three cube_sky sets) and 4 frames of a 4 Mbit/s walking clip at FOV 70 from the
  bitrate test, decoded once to PNG.
- **Bit-identity check** (`bench/identity.py`): those 24 plus 50 pictures drawn the way the earlier
  speed-ups were checked (res_*, versions/*, cube_room_*, seed 7).
- **CPU time**: `time.process_time`, one process, `cv2.setNumThreads(1)`, minimum of 3 repeats per
  picture (cube part: 2) on a shared 8-core VM (Ryzen 9 3900; `uptime` showed loads of 16 to 23
  during the runs). In `bench/e2e.py` the repeats of one picture spread by up to 12 % (Rust cube
  fit: 20 %); in the stage profile, cube pictures by up to 27 %. The variants ran one after another
  in the same process, not interleaved, except in `bench/lines_exact.py`.
- **Builds**: Rust 1.97, `-C target-cpu=x86-64-v3` (AVX2 + FMA, what numpy dispatches to here),
  PyO3 0.30, numpy 2.5.5, scipy 1.18.1, OpenCV 5.1, Python 3.14.

## Where the time goes now

*Measured* on master, per stage, exclusive times summed over the 24 pictures (`bench/stages.py`;
the timers themselves add about 10 %: 126 s timed against 115 s untimed).

```
stage                                          CPU s   share
cube fit: fine residuals (Python)              25.9    20.5 %
cube fit: scipy least_squares own code         23.6    18.7 %   (17.9 fine + 5.7 chamfer)
line search: coarse grid score (numpy)         18.5    14.6 %
line search: Nelder-Mead objective (numpy)     16.5    13.1 %
refine: _step + _fit + edge points + rest      13.1    10.4 %   (_step 5.9, _fit 5.1)
cube fit: chamfer residuals (Python)           11.8     9.4 %
line search: scipy Nelder-Mead own code         4.8     3.8 %
cube search: _start, _iou, loop                 4.2     3.3 %
line fit: scipy least_squares own code          2.2     1.7 %
line fit: residuals                             1.8     1.4 %
join                                            1.6     1.3 %
find_segments (CLAHE, blur, LSD; OpenCV)        1.0     0.8 %
cube association, score, blobs, edge points     1.0     0.8 %
rest (from_lines glue, roll fit, covariance)    0.3     0.3 %
total                                         126.3
```

The median picture takes 2.9 s, nearly all in the line path (2.8 s). The cube path costs nothing
without target-coloured blobs, and up to 33 s with them: three of the 24 pictures (32.9, 12.1 and
6.8 s of cube fitting) are half of the set's total.

**C code or Python?** *Measured* with py-spy (`--native`, `bench/pyspy_split.py`), by the library
the sampled instruction was in:

```
stage                       share  interpreter  numpy C  libc  libm  BLAS/LAPACK  OpenCV
line score (grid and NM)    25.9 %     10 %       63 %     6 %  19 %      0 %        0 %
scipy TRF                   20.8 %     42 %       25 %     6 %   2 %     25 %        0 %
cube fine residuals         17.7 %     35 %       51 %    12 %   1 %      2 %        0 %
refine                      11.8 %     40 %       49 %     8 %   2 %      0 %        1 %
cube chamfer residuals       8.5 %     27 %       47 %    14 %   8 %      1 %        3 %
scipy Nelder-Mead            7.2 %     55 %       38 %     5 %   2 %      0 %        0 %
all                         100 %      31 %       46 %     8 %   7 %      6 %        1 %
```

"numpy C" includes numpy's own per-call work (argument parsing, type resolution, allocating the
result), not just the arithmetic loops: the arrays are small (100 to 2000 elements), so most
numpy calls are dominated by that overhead. Only the coarse grid score works on large arrays
(2556 hypotheses x lines x 3 axes), and it is the one stage where Rust with the same arithmetic
(libm atan and exp) gained little (below). OpenCV is 1 %.

## Prototypes and measured speed-ups

The crate `kernels/` (PyO3, about 1850 lines, 540 of them the TRF port) has:

- `refine.rs`: `lines.refine` whole (edge profiles, robust fits, the texel-row split);
- `fit.rs`: the line score, scipy's Nelder-Mead ported, the coarse grid + Nelder-Mead for every FOV,
  the line residuals and scipy's 2-point Jacobian; plus `score_fast` (Cephes atan/exp polynomials,
  vectorised, not bit-identical);
- `cubes.rs`: the cube projection, `_chamfer`, `_residuals`, and the 2-point Jacobian (only the moved
  cube's part recomputed, as `_PerCube` does);
- `trf.rs`: scipy's `least_squares` (TRF with bounds, cauchy and soft_l1 loss, x_scale), own SVD;
- `lsd`: a binding of the `lsdetect` crate, to compare its LSD with OpenCV's;
- `elsed.rs`: the ELSED line detector, translated from the C++ original (Apache-2.0,
  `kernels/LICENSE-ELSED`) without OpenCV, for `--detector elsed|both`. Its segments are bit-identical
  to the original's on 1099 pictures (376 screenshots, 723 video frames; `results/elsed_check.txt`).

`bench/hybrid.py` builds master's `estimate()` from master's own source with only the calls to
these kernels swapped in, so everything else is master's code.

### Per kernel

*Measured* (`bench/kernels.py`, `bench/summarise_kernels.py`), the 22 pictures with enough lines,
CPU seconds summed over the pictures (minimum of 5 repeats each; the Python Nelder-Mead and
least-squares sides 2 repeats):

```
kernel                                       Python s  Rust s     x   x per picture  agreement
refine                                         12.00    0.31   39.3   20.8 - 51.3    bit-identical 22/22
coarse grid score, one FOV                      0.27    0.23    1.2    1.1 -  2.2    bit-identical 22/22
grid + Nelder-Mead, 61 FOVs (exact score)      36.35   15.42    2.4    1.8 - 11.0    bit-identical 20/22 (*)
grid + Nelder-Mead, 61 FOVs (fast score)       36.35    3.47   10.5    8.0 - 26.4    score within 7e-16 (*)
least_squares, Rust residuals + Jacobian        3.62    1.47    2.5    2.3 -  3.2    bit-identical 22/22 (x, jac)
least_squares, Rust TRF                         3.62    0.22   16.8   10.1 - 71.3    see below
```

Python sides took the minimum of 2 repeats for the two slow rows, Rust of 5, which favours Rust
slightly.

(*) the two others have exact ties in the coarse grid, which numpy's unstable argsort orders
differently from the kernel's stable one: Nelder-Mead then starts elsewhere, and one profile row
ends in another optimum (pitch differs by 1.57, score by 0.015); the final answers were unchanged.
With numpy choosing the starts (`bench/hybrid.py`, exact variant only) they are identical too. The
fast variant still lets the kernel choose, so it keeps this difference at ties.

- The exact grid score gains only 1.2x: per term it is three tangents, libm's atan and exp, the
  same libm calls numpy makes, and numpy runs them in long loops. The fast score (polynomials that
  LLVM vectorises, 4 lanes) is what makes the search 10x: *measured* in Rust alone
  (`examples/bench_score.rs`) 36 to 38 ns per line and hypothesis with libm against 7 to 8 ns
  (100 and 1000 lines).
- Rust TRF: of the 16 starts per picture, every solution agrees with scipy's within 1e-8 in 19 of
  22 pictures; in the other three the largest difference is 4.9e-7, 0.011 and 1.57 (a start that
  ended in another minimum, the last a quarter turn of yaw, the same view). The best fit, which is
  the answer, agreed within 1.1e-7 degrees (74 pictures, below).

### End to end

*Measured* (`bench/e2e.py`, `bench/summarise_e2e.py`), whole `estimate()` = line path + cube path:

```
variant                                          sum s  median s  x (sum)  x per picture: median, range
master                                           119.7    3.06      1.0
1. exact kernels, scipy TRF (bit-identical)       40.8    1.14      2.9    2.6, 1.9 - 5.6
   + fast score                                   28.5    0.53      4.2    5.8, 2.0 - 8.0
2. + Rust TRF for lines and cubes                 14.6    0.41      8.2    7.2, 3.9 - 12.1

line path alone        master 57.7 s; exact 20.5 (2.8x); fast score 8.2 (7.0x); + Rust TRF 6.9 (8.4x)
cube path alone        master 62.0 s; exact 20.2 (3.1x); Rust TRF 7.8 (7.9x)
```

Row 1 was timed with the kernel choosing the Nelder-Mead starts, where 2 of 24 profiles differed
(see the footnote above; the final answers did not). The bit-identical version, with numpy choosing,
was timed again on its own, interleaved with master (`bench/lines_exact.py`): line path 57.7 s ->
20.6 s (2.8x; per picture median 2.7x, 2.2x to 8.0x), identical 24 of 24, so the same cost as in
the table.

The whole-estimate agreement in `bench/e2e.py` reused master's cube result; the Rust cube fits were
compared on their own (`cubes_rs` bit-identical 24/24) and, with everything in, by
`bench/identity.py --fast-trf` on 74 pictures: 1 of 74 bit-identical, determined and source
unchanged in all, largest change where master is determined 1.1e-7 degrees in the value and 2.1e-7
in a range end; among undetermined pictures, one used other lines per axis and one moved from 20.000
to 20.244 inside its 20-to-140 range.

The bit-identical step is held back by two things that only a tolerance allows: the coarse grid
score, whose cost is libm's atan and exp (the same calls numpy makes), and scipy's own TRF code
(19 % of master, more than the residuals once those are in Rust).

What is left in step 2, *measured* with cProfile over the 24 pictures (`bench/hybrid_profile.py`;
cProfile inflates Python code, so these shares overstate it): the Rust calls are 42 % (line search
20 %, least squares 20 %), the cube search (`_start`, `_iou`, with their OpenCV hulls, moments and
fills) about 16 %, other OpenCV calls about 9 %, `join` with `_line_of` and `_slope_error` 6 %,
cube association 3 %, the rest numpy and Python glue.

**Extrapolation, not measured**: porting the cube search, `join` and the association as well (26 %
under cProfile, so at most about 3.8 s of the 14.6 s, of which about 4 points are OpenCV calls that
would not get faster) at 10x for the rest would leave about 11.5 s for the set, about 10x over
master. Beyond that the Rust line search and least squares are the cost; they only shrink by doing
less (fewer FOVs or starts) or by threads inside one picture (the 61 FOVs and 12 cube starts are
independent), which lowers the wall time of a single screenshot on a multi-core machine but not the
CPU time.

## Architecture

**Hybrid (recommended).** Python keeps the CLI, video sampling, image I/O, the HUD mask, OpenCV
preprocessing and LSD, blob finding, `join`, probability and combining, the debug picture and all of
`tools/`. Rust gets the numeric inner loops as `shot2fov._kernels`, built with maturin as an abi3
wheel (one wheel per OS and architecture covers Python 3.12+). The pure-Python code stays as the
reference and as the fallback when the extension is missing, so `uv run` from a source checkout
without Rust keeps working, and every Rust kernel can be tested against it.

**Full rewrite.** One static binary; Python only for the evaluation tools. It must replace, besides
the hybrid's kernels: PNG/JPEG decoding, video decoding and frame seeking, grey/HSV/Lab conversion,
INTER_AREA resize, CLAHE, Gaussian blur, LSD, morphology, connected components, contours, convex
hull, approxPolyDP, minAreaRect, moments, fillConvexPoly, Sobel, the 3x3 L2 distance transform,
eigh, the probability module and the CLI. None of these can be bit-identical without re-deriving
OpenCV's fixed-point arithmetic. They are 1 % of master's CPU time and roughly 10 % of the fastest
hybrid's (cProfile), already compiled code, so a rewrite would be about as fast as a hybrid that also
ports the cube search and `join` (*extrapolation*: about 10x), minus some call overhead.
*Estimate*: about 3 times the work of the hybrid (20 to 25 days against 7).

## Crate choices

- **Bindings**: `pyo3` + `numpy` (+ maturin). Used in the prototype; plain `Vec<f64>` inside, numpy
  arrays only at the boundary.
- **LSD**: keep OpenCV's in the hybrid. For a rewrite: `lsdetect` 0.4 (pure Rust, MIT/Apache,
  written from the IPOL article): *measured* about as fast as OpenCV's (0.88 s against 0.94 s for
  the 24 pictures in the last run, 0.75 against 0.76 in an earlier one; `bench/lsd_compare.py`), but
  on pictures with over 100 segments only 20 to 60 % of OpenCV's have a counterpart within 1.5 px,
  and end to end it moved determined answers by up to 0.23 degrees (all within master's range) and
  changed determined or source on 2 of 24 pictures. A port of OpenCV's
  `lsd.cpp` would be needed to keep the segments, and it is only identical if its input (resize,
  CLAHE, blur) is too. A young single-author crate is also a maintenance risk.
- **Image I/O**: `image` (PNG decoding is lossless, so identical pixels; JPEG decoders differ from
  libjpeg-turbo in the last bit).
- **Video**: `ffmpeg-sidecar` (runs the `ffmpeg` binary, raw BGR frames on a pipe; no linking, needs
  ffmpeg installed) over `ffmpeg-next` (links libav*, needs its headers and matching versions at
  build time). Frame seeking and the YUV-to-BGR conversion must match what OpenCV's FFmpeg backend
  does, or frames differ.
- **Image ops for a rewrite**: `imageproc` (connected components, contours, convex hull,
  min-area rectangle, Douglas-Peucker, morphology, drawing); CLAHE would be an own port (OpenCV's
  is a few hundred lines).
- **Least squares, Nelder-Mead**: own ports of scipy's (done: `trf.rs`, `nelder_mead` in `fit.rs`).
  Of the crates looked at, `levenberg-marquardt` is MINPACK's LM without bounds or robust loss, and
  `argmin` would need checking step by step against scipy to give the same answers. Matrices are at
  most 15 columns:
  hand-written QR and Jacobi SVD are enough; `nalgebra` or `faer` if more linear algebra comes.
- **Parallelism**: `rayon`, only if single-picture latency matters; the CLI already runs pictures in
  parallel.

## Effort per module (estimates)

For someone who knows this code; "done" means a working, measured prototype exists in `kernels/`.

```
module                                   state            to production   bit-identical?
refine                                   done             0.5 day         yes (measured)
line search: grid + Nelder-Mead          done             0.5 day         yes, numpy picks starts (measured)
line search: fast score                  done             0.5 day         no, scores within 7e-16
line residuals + Jacobian                done             0.5 day         yes (measured)
cube residuals + Jacobian                done             0.5 day         yes (measured)
TRF least_squares                        done             2 days          no (SVD), tests vs scipy
cube search (_start, _iou)               not started      1-2 days        hard: OpenCV hull/moments/fill
association, score, covariance, join     not started      1-2 days        mostly; eigh not
packaging: maturin, abi3 wheels, CI,     not started      2 days          -
  Python fallback, kernel tests
--- full rewrite only ---
OpenCV replacements (above)              not started      8-12 days       no
video decoding + seeking                 not started      2 days          no
probability, CLI, JSON, debug picture    not started      3 days          probability yes, rest n/a
```

Hybrid step 1: about 4 days; step 2: about 3 more. Full rewrite: about 20 to 25 days.

## Keeping the results

Policy, by kind of change:

- **Bit-identical** (step 1): a kernel that replaces numpy/scipy arithmetic must give the same bits
  for every field of `Result` (cube edges included) on the 74-picture identity set
  (`bench/identity.py`), and on every new set added later. This was reached by writing each
  operation in numpy's order and precision, which needed these findings (all checked against the
  real libraries):
  - numpy's `sum` is pairwise (blocks of 8, from 0); float32 arrays sum in float32
    (`num.rs::pairwise`);
  - comparisons with a Python float happen in the array's type (NEP 50): `tot > 1e-6` is float32;
  - `(n, 2) @ (2,)` (and the stacked matmul in `_chamfer`) rounds as `fma(x, u0, y * u1)`, as
    OpenBLAS's kernel for this CPU does; a single row rounds as a plain dot;
  - OpenCV 5.1's `remap` (INTER_LINEAR, float maps) is two float32 lerps as FMAs; the 1/32-pixel
    quantised bilinear model of OpenCV's older remap code matched 2 % of samples;
  - scipy's finite-difference Jacobian is the transpose of a C array, and BLAS rounds `J.T @ f`
    by layout: a C-ordered Jacobian with identical values changed the TRF path after one step;
  - `np.argsort` is not stable: the coarse grid has exact ties (2 of 24 pictures), and numpy's
    order decides which starts Nelder-Mead gets. Either numpy keeps choosing (the prototype does),
    or master switches to `kind="stable"` first, as its own validated change.
  These also mean master's own bits depend on OpenBLAS's kernel for the CPU and on the OpenCV
  version. The Rust kernels do not use either, but call the system libm (atan, exp, sin, cos,
  hypot) as numpy does, so both depend on the libm version alike.
- **Tolerance** (step 2, and any OpenCV replacement): on the identity set, every determined answer
  within 0.001 degree of master and no change of determined or source; then the full ground truth:
  `uv run python tools/eval_shots.py data/<sets>/* --grid --csv ...` and `tools/summarise.py`,
  compared with docs/accuracy.md: pictures answered, worst errors, and truth inside the stated range
  (771 of 772) must not get worse; the same for `tools/eval_frames.py` on the video frames. A change
  that only passes on the 24 standard poses is not enough; `fov070_grid` has found the faults so far.
- **Tests**: a kernel test runs Python and Rust on recorded inputs (segments, lines, blobs) and
  compares bits or tolerances; CI runs it and the identity set.

## Risks

- **Decisions on thresholds.** `determined` rests on hard cuts (range 4 degrees, |r| > 4 for
  rival FOVs, 5 lines, 3 lines per axis, roll gain 4, cube scores 0.5 and 0.4). A 1e-12 change can
  move a line across |r| = 4 and widen a range. *Measured*: no flip in 24 pictures with the fast
  score and the Rust TRF; 2 flips with a different LSD. Needs the full sets, not 24 pictures.
- **Ill-conditioned covariances.** On a spurious cube fit (fov110_46, score 7, rejected anyway) the
  Rust TRF's range end differed by 8.6 degrees from scipy's while the fitted value agreed to 3e-10;
  on another rejected fit (fov030_13) the value differed by 3e-4 (*measured*). Any check of ranges
  must exclude fits that are thrown away, or it will chase noise.
- **Undetermined answers are arbitrary.** A head-on view gave 20 degrees on master and 140 with
  another LSD, both "not determined, 20 to 140": tolerance checks must compare ranges and decisions
  there, not the value.
- **Two implementations.** Every estimator change has to be made in Python and Rust, or the Python
  reference retired. The method still changes (the last commits before the speed-ups added the
  roll fit and the cube checks); the kernels are the parts that changed least, which is a reason to
  stop at the hybrid.
- **Build and distribution.** Today `uv sync` needs no compiler. With Rust: wheels per platform from
  CI, and the Python fallback for everyone else. Contributors need a Rust toolchain to change
  kernels. The prototype is built for x86-64-v3 (AVX2, FMA) and without abi3; a wheel for everyone
  needs a baseline build with runtime dispatch for the vectorised score (`mul_add` stays correct
  without FMA hardware, through libm's fma, only slower), and PyO3's abi3 feature.
- **Library drift.** `remap`'s rounding is specific to the OpenCV version, matmul's to the BLAS
  kernel, sorting and summation to numpy's implementation. The identity set catches a change, but
  bit-identity holds per environment, not in general.
- **Local minima.** The least-squares fits from 16 starts are not all well-posed: with the Rust TRF,
  one start in each of 2 of 22 pictures ended in another minimum than scipy's (*measured*). The best
  fit did not change, but the rival-FOV widening of the range looks at all fits, so a start that
  lands elsewhere can widen or narrow a range.

## Reproducing

Set `SHOT2FOV_BENCH_DATA` (the directory with the screenshot sets) and `SHOT2FOV_BENCH_VIDEO` (the
clip) first, see `bench/common.py`; `CARGO_TARGET_DIR` to keep build artefacts elsewhere than the
temp dir. The outputs behind this plan are in `results/`.

```
rust/build.sh                                  # uv sync --extra rust, capped at 2 jobs and 4 GB
.venv/bin/python rust/bench/verify.py DATA/* VERSIONS/* --out OUT --workers 3
.venv/bin/python rust/bench/summarise_verify.py OUT/verify.jsonl
.venv/bin/python rust/bench/stable_check.py OUT/verify.jsonl
.venv/bin/python tools/summarise.py OUT/eval_python.csv     # and eval_fast.csv; tools/eval_combine.py the same
.venv/bin/python rust/bench/video_check.py VIDEO --frames 60 --workers 3
.venv/bin/python rust/bench/stages.py --json S.json && .venv/bin/python rust/bench/summarise_stages.py S.json
py-spy record --native --format raw -o P.txt -- .venv/bin/python rust/bench/run_all.py   # 70 MB, not kept
.venv/bin/python rust/bench/pyspy_split.py P.txt
.venv/bin/python rust/bench/kernels.py --json K.json && .venv/bin/python rust/bench/summarise_kernels.py K.json
RAYON_NUM_THREADS=1 .venv/bin/python rust/bench/lsd_compare.py   # needs the kernels built with -F lsd
rust/cargo.sh run --release --example bench_score
SHOT2FOV_ELSED_REF=DIR .venv/bin/python rust/bench/elsed_check.py DATA/* VERSIONS/* --frames FRAMES   # DIR: pyelsed
```
