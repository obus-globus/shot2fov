//! ELSED (Enhanced Line SEgment Drawing), a line segment detector, translated to Rust.
//!
//! This file is a derivative work of ELSED by Iago Suarez, Jose M. Buenaposada and Luis Baumela
//! (https://github.com/iago-suarez/ELSED, commit 1878213, files src/ELSED.cpp, src/EdgeDrawer.cpp,
//! src/FullSegmentInfo.cpp and src/Utils.h), licensed under the Apache License, Version 2.0; a copy
//! of that licence is in ../LICENSE-ELSED. Changes from the original: translated from C++ to Rust,
//! without OpenCV; the Gaussian blur before detection is left to the caller (shot2fov does it with
//! cv2.GaussianBlur, as ELSED does with cv::GaussianBlur); the Sobel derivatives are computed here.
//! The arithmetic follows the C++ in type and order (float where it uses float, the same integer
//! sums), so that the segments come out the same: rust/bench/elsed_check.py compares them with a
//! build of the original.
//!
//!   Suarez, I., Buenaposada, J. M., & Baumela, L. (2022). ELSED: Enhanced line SEgment drawing.
//!   Pattern Recognition, 127, 108619.
//!
//! The method: pixels whose gradient is a local maximum are anchors; from each anchor, edges are
//! drawn by following the gradient's ridge, and as soon as enough drawn pixels lie on a line, the
//! line is followed instead, jumping over small gaps and junctions where the gradient beyond them
//! continues along it. Every segment is then validated by the gradient direction along it.

use std::f64::consts::{FRAC_PI_2, PI};

const EDGE_VERTICAL: u8 = 0;
const EDGE_HORIZONTAL: u8 = 255;

const NO_EDGE_PIXEL: u8 = 0;
const EDGE_PIXEL: u8 = 255;
const ANCHOR_PIXEL: u8 = 204;
const SEGMENT_INLIER_PX: u8 = 153;
const SEGMENT_OUTLIER_PX: u8 = 102;
const JUNCTION_PX: u8 = 152;

const LEFT: u8 = 1;
const RIGHT: u8 = 2;
const UP: u8 = 3;
const DOWN: u8 = 4;

const SKIP_EDGE_PT: i32 = 2;
const MAX_OUTLIERS_TH: usize = 3;

/// ELSED's parameters, as in ELSEDParams (the blur's are the caller's).
#[derive(Clone, Debug)]
pub struct Params {
    pub gradient_threshold: i16,
    pub anchor_threshold: u8,
    pub scan_interval: i32,
    pub min_line_len: i32,
    pub line_fit_err_threshold: f32,
    pub px_to_segment_dist_th: f32,
    pub junction_eigenvals_th: f64,
    pub junction_angle_th: f64,
    pub validation_th: f64,
    pub validate: bool,
    pub treat_junctions: bool,
    pub junction_sizes: Vec<i32>,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            gradient_threshold: 30,
            anchor_threshold: 8,
            scan_interval: 2,
            min_line_len: 15,
            line_fit_err_threshold: 0.2,
            px_to_segment_dist_th: 1.5,
            junction_eigenvals_th: 10.0,
            junction_angle_th: 10.0 * (PI / 180.0),
            validation_th: 0.15,
            validate: true,
            treat_junctions: true,
            junction_sizes: vec![5, 7, 9],
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Px {
    x: i32,
    y: i32,
}

const fn px(x: i32, y: i32) -> Px {
    Px { x, y }
}

/// Gradients of the (blurred) picture: Sobel derivatives, |dx| + |dy| with and without the
/// threshold, and which way the edge runs.
struct Grad {
    w: i32,
    h: i32,
    dx: Vec<i16>,
    dy: Vec<i16>,
    g: Vec<i16>,
    dir: Vec<u8>,
}

impl Grad {
    /// cv::Sobel(img, CV_16S, ksize 3, BORDER_REPLICATE) in x and y, then computeGradients.
    fn new(img: &[u8], w: usize, h: usize, threshold: i16) -> Grad {
        let at = |x: isize, y: isize| -> i32 {
            let xc = x.clamp(0, w as isize - 1) as usize;
            let yc = y.clamp(0, h as isize - 1) as usize;
            img[yc * w + xc] as i32
        };
        let n = w * h;
        let (mut dx, mut dy) = (vec![0i16; n], vec![0i16; n]);
        let (mut g, mut dir) = (vec![0i16; n], vec![0u8; n]);
        for y in 0..h as isize {
            for x in 0..w as isize {
                let gx = (at(x + 1, y - 1) - at(x - 1, y - 1)) + 2 * (at(x + 1, y) - at(x - 1, y))
                    + (at(x + 1, y + 1) - at(x - 1, y + 1));
                let gy = (at(x - 1, y + 1) - at(x - 1, y - 1)) + 2 * (at(x, y + 1) - at(x, y - 1))
                    + (at(x + 1, y + 1) - at(x + 1, y - 1));
                let i = y as usize * w + x as usize;
                dx[i] = gx as i16;
                dy[i] = gy as i16;
                let (ax, ay) = (gx.abs() as i16, gy.abs() as i16);
                let sum = ax + ay;
                g[i] = if sum < threshold { 0 } else { sum };
                dir[i] = if ax >= ay { EDGE_VERTICAL } else { EDGE_HORIZONTAL };
            }
        }
        Grad { w: w as i32, h: h as i32, dx, dy, g, dir }
    }

    #[inline(always)]
    fn g_at(&self, i: i32) -> i16 {
        self.g[i as usize]
    }
}

/// FullSegmentInfo: a segment being drawn, its pixels (a range of the drawer's pixel list) and its
/// least-squares line, kept up to date as pixels are added and removed.
#[derive(Clone, Debug)]
struct Seg {
    sum_x: i64,
    sum_y: i64,
    sum_xy: i64,
    sum_x2: i64,
    n: u32,
    dx: i32,
    dy: i32,
    horizontal: bool,
    endpoints: [f32; 4],
    eq: [f64; 3],
    first_px: Px,
    prev_first_px: Px,
    last_px: Px,
    prev_last_px: Px,
    first_idx: i32,
    last_idx: i32,
    sorted: bool,
    first_ext: bool,
    second_ext: bool,
}

impl Seg {
    fn new() -> Seg {
        Seg {
            sum_x: 0,
            sum_y: 0,
            sum_xy: 0,
            sum_x2: 0,
            n: 0,
            dx: 0,
            dy: 0,
            horizontal: false,
            endpoints: [0.0; 4],
            eq: [0.0; 3],
            first_px: px(0, 0),
            prev_first_px: px(0, 0),
            last_px: px(0, 0),
            prev_last_px: px(0, 0),
            first_idx: -1,
            last_idx: -1,
            sorted: true,
            first_ext: false,
            second_ext: false,
        }
    }

    fn init(&mut self, pts: &[Px], start: i32) {
        let s = start as usize;
        let back = pts[pts.len() - 1];
        self.dx = back.x - pts[s].x;
        self.dy = back.y - pts[s].y;
        self.horizontal = self.dx.abs() >= self.dy.abs();
        self.line_fit(pts, start);
        self.first_px = pts[s];
        self.last_px = back;
        self.prev_first_px = pts[s + 1];
        self.prev_last_px = pts[pts.len() - 2];
        self.first_idx = start;
        self.last_idx = pts.len() as i32 - 1;
        self.sorted = true;
        self.first_ext = false;
        self.second_ext = false;
    }

    #[inline(always)]
    fn is_inlier(&self, x: i32, y: i32, th: f64) -> bool {
        let d = self.eq[0] * x as f64 + self.eq[1] * y as f64 + self.eq[2];
        d.abs() < th
    }

    fn add_pixel(&mut self, x: i32, y: i32, index: i32, at_end: bool) {
        self.new_point(x, y);
        if at_end {
            self.prev_last_px = self.last_px;
            self.last_px = px(x, y);
        } else {
            self.prev_first_px = self.first_px;
            self.first_px = px(x, y);
        }
        self.last_idx = index;
        self.sorted = self.sorted && at_end;
    }

    fn finish(&mut self) {
        let e = self.eq;
        let a1 = (e[1] * e[1]) as f32;
        let a2 = (e[0] * e[0]) as f32;
        let a3 = (e[0] * e[1]) as f32;
        let a4 = (e[2] * e[0]) as f32;
        let a5 = (e[2] * e[1]) as f32;
        let (fx, fy) = (self.first_px.x as f32, self.first_px.y as f32);
        self.endpoints[0] = a1 * fx - a3 * fy - a4;
        self.endpoints[1] = a2 * fy - a3 * fx - a5;
        let (lx, ly) = (self.last_px.x as f32, self.last_px.y as f32);
        self.endpoints[2] = a1 * lx - a3 * ly - a4;
        self.endpoints[3] = a2 * ly - a3 * lx - a5;
    }

    fn skip_positions(&mut self, pixels: &[Px]) {
        self.subtract(self.first_px);
        self.subtract(self.prev_first_px);
        self.first_idx += SKIP_EDGE_PT;
        self.last_idx += SKIP_EDGE_PT;
        self.first_px = pixels[self.first_idx as usize];
        self.last_px = pixels[pixels.len() - 1];
        self.prev_first_px = pixels[self.first_idx as usize + 1];
        self.prev_last_px = pixels[self.last_idx as usize - 1];
        self.dx = self.last_px.x - self.first_px.x;
        self.dy = self.last_px.y - self.first_px.y;
        let h = self.dx.abs() >= self.dy.abs();
        if h != self.horizontal {
            self.horizontal = h;
            self.line_fit(pixels, self.first_idx);
        } else {
            self.new_point(self.prev_last_px.x, self.prev_last_px.y);
            self.new_point(self.last_px.x, self.last_px.y);
        }
    }

    fn fit_error(&self, pixels: &[Px]) -> f64 {
        let mut err = 0.0f64;
        for i in self.first_idx..=self.last_idx {
            let p = pixels[i as usize];
            let d = self.eq[0] * p.x as f64 + self.eq[1] * p.y as f64 + self.eq[2];
            err += d * d;
        }
        err / self.n as f64
    }

    fn remove_last_px(&mut self, from_end: bool) {
        self.subtract(if from_end { self.last_px } else { self.first_px });
        if from_end {
            self.last_px = self.prev_last_px;
            self.prev_last_px = px(-1, -1);
        } else {
            self.first_px = self.prev_first_px;
            self.prev_first_px = px(-1, -1);
        }
        self.last_idx -= 1;
    }

    fn line_fit(&mut self, pts: &[Px], start: i32) {
        self.sum_x = 0;
        self.sum_y = 0;
        self.sum_xy = 0;
        self.sum_x2 = 0;
        self.n = (pts.len() as i32 - start) as u32;
        for p in &pts[start as usize..] {
            let (i, d) = if self.horizontal { (p.x, p.y) } else { (p.y, p.x) };
            self.sum_x += i as i64;
            self.sum_y += d as i64;
            self.sum_x2 += (i * i) as i64;
            self.sum_xy += (i * d) as i64;
        }
        self.line_eq();
    }

    fn new_point(&mut self, x: i32, y: i32) {
        let (i, d) = if self.horizontal { (x, y) } else { (y, x) };
        self.n += 1;
        self.sum_x += i as i64;
        self.sum_y += d as i64;
        self.sum_x2 += (i * i) as i64;
        self.sum_xy += (i * d) as i64;
        self.line_eq();
    }

    fn subtract(&mut self, p: Px) {
        let (i, d) = if self.horizontal { (p.x, p.y) } else { (p.y, p.x) };
        self.n = self.n.wrapping_sub(1);
        self.sum_x -= i as i64;
        self.sum_y -= d as i64;
        self.sum_x2 -= (i * i) as i64;
        self.sum_xy -= (i * d) as i64;
        self.line_eq();
    }

    fn line_eq(&mut self) {
        let n = self.n as i64;
        self.eq[2] = (self.sum_y * self.sum_x2 - self.sum_x * self.sum_xy) as f64;
        if self.horizontal {
            self.eq[0] = (n * self.sum_xy - self.sum_x * self.sum_y) as f64;
            self.eq[1] = (self.sum_x * self.sum_x - n * self.sum_x2) as f64;
        } else {
            self.eq[1] = (n * self.sum_xy - self.sum_x * self.sum_y) as f64;
            self.eq[0] = (self.sum_x * self.sum_x - n * self.sum_x2) as f64;
        }
        let s = 1.0 / (self.eq[0] * self.eq[0] + self.eq[1] * self.eq[1]).sqrt();
        for v in self.eq.iter_mut() {
            *v *= s;
        }
        if self.dx as f64 * -self.eq[1] + self.dy as f64 * self.eq[0] < 0.0 {
            self.eq = [-self.eq[0], -self.eq[1], -self.eq[2]];
        }
    }
}

struct Branch {
    direction: u8,
    px: Px,
    first_side: bool,
    pixels: Vec<Px>,
}

fn last_pixel_from_direction(p: Px, dir: u8) -> Px {
    match dir {
        UP => px(p.x, p.y + 1),
        DOWN => px(p.x, p.y - 1),
        LEFT => px(p.x + 1, p.y),
        RIGHT => px(p.x - 1, p.y),
        _ => px(-1, -1),
    }
}

fn inverse_direction(dir: u8) -> u8 {
    match dir {
        RIGHT => LEFT,
        LEFT => RIGHT,
        UP => DOWN,
        _ => UP,
    }
}

fn direction_from_line_eq(eq: &[f64; 3]) -> u8 {
    let (lx, ly) = (-eq[1], eq[0]);
    if lx.abs() > ly.abs() {
        if lx > 0.0 { RIGHT } else { LEFT }
    } else if ly > 0.0 {
        DOWN
    } else {
        UP
    }
}

fn circular_dist(a: f64, b: f64, m: f64) -> f64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    (hi - lo).min(lo + (m - hi))
}

/// The pixels of the line from (x0, y0) to (x1, y1), both included.
fn bresenham(x0: i32, y0: i32, x1: i32, y1: i32) -> Vec<Px> {
    let mut out = Vec::new();
    let (mut dx, mut dy) = (x1 - x0, y1 - y0);
    let xi = if dx < 0 { -1 } else { 1 };
    let yi = if dy < 0 { -1 } else { 1 };
    let (mut x, mut y) = (x0, y0);
    dx = dx.abs();
    dy = dy.abs();
    if dx >= dy {
        let mut p = 2 * dy - dx;
        while x != x1 {
            out.push(px(x, y));
            if p >= 0 {
                y += yi;
                p += 2 * dy - 2 * dx;
            } else {
                p += 2 * dy;
            }
            x += xi;
        }
    } else {
        let mut p = 2 * dx - dy;
        while y != y1 {
            out.push(px(x, y));
            if p >= 0 {
                x += xi;
                p += 2 * dx - 2 * dy;
            } else {
                p += 2 * dx;
            }
            y += yi;
        }
    }
    out.push(px(x1, y1));
    out
}

/// The next pixel of an edge drawn along the gradient's ridge, from px coming from last; false at the
/// picture's border or where the gradient is below the threshold.
fn next_px_by_gradient(gr: &Grad, grad_dir: u8, p: &mut Px, last: &mut Px) -> bool {
    let (w, h) = (gr.w, gr.h);
    let mut i = p.y * w + p.x;
    let (lx, ly) = (last.x, last.y);
    *last = *p;
    if grad_dir == EDGE_HORIZONTAL {
        if lx < p.x {
            if p.x == w - 1 || p.y == 0 || p.y == h - 1 {
                return false;
            }
            i += 1;
            p.x += 1;
            let (g1, g2, g3) = (gr.g_at(i - w), gr.g_at(i), gr.g_at(i + w));
            if g1 > g2 && g1 > g3 {
                p.y -= 1;
            } else if g3 > g2 && g3 > g1 {
                p.y += 1;
            }
        } else if lx > p.x {
            if p.x == 0 || p.y == 0 || p.y == h - 1 {
                return false;
            }
            i -= 1;
            p.x -= 1;
            let (g1, g2, g3) = (gr.g_at(i - w), gr.g_at(i), gr.g_at(i + w));
            if g1 > g2 && g1 > g3 {
                p.y -= 1;
            } else if g3 > g2 && g3 > g1 {
                p.y += 1;
            }
        } else if ly < p.y {
            if p.y == h - 1 || p.x == 0 || p.x == w - 1 {
                return false;
            }
            i += w;
            p.y += 1;
            if gr.g_at(i - 1) > gr.g_at(i + 1) {
                p.x -= 1;
            } else {
                p.x += 1;
            }
        } else {
            if p.y == 0 || p.x == 0 || p.x == w - 1 {
                return false;
            }
            i -= w;
            p.y -= 1;
            if gr.g_at(i - 1) > gr.g_at(i + 1) {
                p.x -= 1;
            } else {
                p.x += 1;
            }
        }
    } else if ly < p.y {
        if p.y == h - 1 || p.x == 0 || p.x == w - 1 {
            return false;
        }
        i += w;
        p.y += 1;
        let (g1, g2, g3) = (gr.g_at(i + 1), gr.g_at(i), gr.g_at(i - 1));
        if g1 > g2 && g1 > g3 {
            p.x += 1;
        } else if g3 > g2 && g3 > g1 {
            p.x -= 1;
        }
    } else if ly > p.y {
        if p.y == 0 || p.x == 0 || p.x == w - 1 {
            return false;
        }
        i -= w;
        p.y -= 1;
        let (g1, g2, g3) = (gr.g_at(i + 1), gr.g_at(i), gr.g_at(i - 1));
        if g1 > g2 && g1 > g3 {
            p.x += 1;
        } else if g3 > g2 && g3 > g1 {
            p.x -= 1;
        }
    } else if lx < p.x {
        if p.x == w - 1 || p.y == 0 || p.y == h - 1 {
            return false;
        }
        i += 1;
        p.x += 1;
        if gr.g_at(i - w) > gr.g_at(i + w) {
            p.y -= 1;
        } else {
            p.y += 1;
        }
    } else {
        if p.x == 0 || p.y == 0 || p.y == h - 1 {
            return false;
        }
        i -= 1;
        p.x -= 1;
        if gr.g_at(i - w) > gr.g_at(i + w) {
            p.y -= 1;
        } else {
            p.y += 1;
        }
    }
    gr.g_at(p.y * w + p.x) != 0
}

/// getProjectionPtn: the foot of p on the line l (a, b, c), in float as the original.
fn projection(l: [f32; 3], p: (f32, f32)) -> (f32, f32) {
    let dot = 0.0f32 + l[0] * p.0 + l[1] * p.1 + l[2] * 1.0;
    if dot == 0.0 {
        return p;
    }
    let r2 = [l[1], -l[0], l[0] * p.1 - l[1] * p.0];
    let c = [l[1] * r2[2] - l[2] * r2[1], l[2] * r2[0] - l[0] * r2[2], l[0] * r2[1] - l[1] * r2[0]];
    (c[0] / c[2], c[1] / c[2])
}

/// findNextPxWithProjection: the pixel step pixels along the line from p's foot on it, moved to the
/// largest gradient of the 2x2 pixels there; false outside the picture or without gradient.
fn next_px_by_projection(gr: &Grad, eq: [f32; 3], invert: bool, step: i32, p: &mut Px) -> bool {
    let (w, h) = (gr.w, gr.h);
    let r = projection(eq, (p.x as f32, p.y as f32));
    let s = step as f32;
    let (ex, ey) = if !invert { (r.0 - s * eq[1], r.1 + s * eq[0]) } else { (r.0 + s * eq[1], r.1 - s * eq[0]) };
    if ex < 0.0 || ex >= w as f32 || ey < 0.0 || ey >= h as f32 {
        return false;
    }
    let (x, y) = (ex as i32, ey as i32);
    let g1 = gr.g_at(y * w + x);
    let g2 = gr.g_at(y * w + (x + 1).min(w - 1));
    let g3 = gr.g_at((y + 1).min(h - 1) * w + x);
    let g4 = gr.g_at((y + 1).min(h - 1) * w + (x + 1).min(w - 1));
    let (nx, ny, g);
    if g2 > g1 {
        if g3 > g2 {
            if g4 > g3 {
                (nx, ny, g) = ((x + 1).min(w), (y + 1).min(h), g4);
            } else {
                (nx, ny, g) = (x, (y + 1).min(h), g3);
            }
        } else if g4 > g2 {
            (nx, ny, g) = ((x + 1).min(w), (y + 1).min(h), g4);
        } else {
            (nx, ny, g) = ((x + 1).min(w), y, g2);
        }
    } else if g3 > g1 {
        if g4 > g3 {
            (nx, ny, g) = ((x + 1).min(w), (y + 1).min(h), g4);
        } else {
            (nx, ny, g) = (x, (y + 1).min(h), g3);
        }
    } else if g4 > g1 {
        (nx, ny, g) = ((x + 1).min(w), (y + 1).min(h), g4);
    } else {
        (nx, ny, g) = (x, y, g1);
    }
    *p = px(nx, ny);
    g != 0
}

struct Drawer<'a> {
    gr: &'a Grad,
    par: &'a Params,
    edge: Vec<u8>,
    pixels: Vec<Px>,
    segments: Vec<Seg>,
    stack: Vec<Branch>,
}

impl Drawer<'_> {
    #[inline(always)]
    fn idx(&self, p: Px) -> usize {
        (p.y * self.gr.w + p.x) as usize
    }

    /// canSegmentBeExtended: whether the segment goes on past a gap or junction at its end
    /// (by_end) or start; the pixels across the gap and beyond it go to ext.
    fn can_extend(&self, ls: usize, by_end: bool, ext: &mut Vec<Px>) -> bool {
        let gr = self.gr;
        let seg = &self.segments[ls];
        let th = self.par.px_to_segment_dist_th as f64;
        let first = if by_end { seg.last_px } else { seg.first_px };
        let mut to_validate: Vec<Px> = Vec::new();
        for &size in &self.par.junction_sizes {
            if seg.n as i32 <= size {
                break;
            }
            let mut p = first;
            let eqf = [seg.eq[0] as f32, seg.eq[1] as f32, seg.eq[2] as f32];
            if !next_px_by_projection(gr, eqf, !by_end, size, &mut p) {
                continue;
            }
            *ext = bresenham(first.x, first.y, p.x, p.y);
            let mut last = ext[ext.len().saturating_sub(2)];
            for _ in 0..size {
                let d = if seg.horizontal { EDGE_HORIZONTAL } else { EDGE_VERTICAL };
                if !next_px_by_gradient(gr, d, &mut p, &mut last) {
                    ext.clear();
                    break;
                }
                if seg.is_inlier(p.x, p.y, th) {
                    ext.push(p);
                    to_validate.push(p);
                } else {
                    ext.clear();
                    break;
                }
            }
            if ext.is_empty() {
                continue;
            }
            let eq = seg.eq;
            let mut theta = eq[0].atan2(eq[1]) + FRAC_PI_2;
            while theta < 0.0 {
                theta += PI;
            }
            while theta >= PI {
                theta -= PI;
            }
            let (mut a, mut b, mut d) = (0.0f32, 0.0f32, 0.0f32);
            let (v0, v1) = (to_validate[0], to_validate[to_validate.len() - 1]);
            let horiz = (v1.x - v0.x).abs() >= (v1.y - v0.y).abs();
            for q in &to_validate {
                for off in [-1, 0, 1] {
                    let (xo, yo) = if horiz { (0, off) } else { (off, 0) };
                    let i = ((gr.h - 1).min((q.y + yo).max(0)) * gr.w + (gr.w - 1).min((q.x + xo).max(0))) as usize;
                    let (gx, gy) = (gr.dx[i] as i32, gr.dy[i] as i32);
                    a += (gx * gx) as f32;
                    b += (gx * gy) as f32;
                    d += (gy * gy) as f32;
                }
            }
            let tmp = a * a - d * d;
            let s1 = a * a + 2.0 * b * b + d * d;
            let s2 = (tmp * tmp + 4.0 * b * b * (a + d) * (a + d)).sqrt();
            let mut angle = -0.5f32 * (2.0 * a * b + 2.0 * b * d).atan2(tmp);
            while angle < 0.0 {
                angle = (angle as f64 + PI) as f32;
            }
            while angle as f64 >= PI {
                angle = (angle as f64 - PI) as f32;
            }
            let eig = ((s1 + s2) as f64 / ((s1 - s2) as f64 + 0.00001)).sqrt() > self.par.junction_eigenvals_th;
            let ang = circular_dist(theta, angle as f64, PI) < self.par.junction_angle_th;
            if !eig || !ang {
                continue;
            }
            return true;
        }
        false
    }

    fn add_junction_pixels(&mut self, junction: &[Px], ls: usize, first_side: bool) {
        let th = self.par.px_to_segment_dist_th as f64;
        if first_side {
            self.segments[ls].first_ext = true;
        } else {
            self.segments[ls].second_ext = true;
        }
        for (i, &j) in junction.iter().enumerate() {
            let k = self.idx(j);
            if self.segments[ls].is_inlier(j.x, j.y, th) {
                self.edge[k] = if i < junction.len() / 2 { JUNCTION_PX } else { SEGMENT_INLIER_PX };
                self.pixels.push(j);
                let n = self.pixels.len() as i32 - 1;
                self.segments[ls].add_pixel(j.x, j.y, n, first_side);
            } else {
                self.edge[k] = SEGMENT_OUTLIER_PX;
            }
        }
    }

    /// drawEdgeTreeStack: draw the branches on the stack, fitting and following segments.
    fn draw_tree(&mut self, anchor: Px, initial: &mut Vec<Px>, first_anchor_direction: bool) {
        let gr = self.gr;
        let w = gr.w;
        let min_len = self.par.min_line_len;
        let th = self.par.px_to_segment_dist_th as f64;
        let fit_th = self.par.line_fit_err_threshold as f64;
        let mut ext: Vec<Px> = Vec::with_capacity(min_len as usize);
        let mut outliers: Vec<Px> = Vec::new();
        let mut segment = false;
        let mut first_branch = true;
        let is_anchor_first_px = self.pixels[self.pixels.len() - 1] == anchor && first_anchor_direction;
        self.segments.push(Seg::new());
        let mut ls = self.segments.len() - 1;
        let mut index: i32 = 0;
        let mut p = px(0, 0);
        let mut last = px(0, 0);

        while !self.stack.is_empty() {
            let mut pop = true;
            let bi = self.stack.len() - 1;
            let mut initial_idx = self.pixels.len() as i32;
            if first_branch && is_anchor_first_px {
                initial_idx -= 1;
            }
            let direction = self.stack[bi].direction;
            p = self.stack[bi].px;
            let add_first = self.stack[bi].first_side;
            let bp = std::mem::take(&mut self.stack[bi].pixels);
            self.pixels.extend_from_slice(&bp);
            self.stack[bi].pixels = bp;
            let mut last_checked = initial_idx;
            outliers.clear();
            let mut overwritten = false;
            last = last_pixel_from_direction(p, direction);
            let mut grad_dir = if direction == DOWN || direction == UP { EDGE_VERTICAL } else { EDGE_HORIZONTAL };
            let mut local_init = false;

            while outliers.len() <= MAX_OUTLIERS_TH {
                if !next_px_by_gradient(gr, grad_dir, &mut p, &mut last) {
                    break;
                }
                index = p.y * w + p.x;
                let e = self.edge[index as usize];
                overwritten = e == SEGMENT_INLIER_PX || e == JUNCTION_PX || e == EDGE_PIXEL;
                if overwritten {
                    break;
                }
                if segment {
                    if self.segments[ls].is_inlier(p.x, p.y, th) {
                        self.edge[index as usize] = SEGMENT_INLIER_PX;
                        self.pixels.push(p);
                        outliers.clear();
                        let n = self.pixels.len() as i32 - 1;
                        let s = &mut self.segments[ls];
                        s.add_pixel(p.x, p.y, n, add_first);
                        if add_first {
                            s.first_ext = false;
                        } else {
                            s.second_ext = false;
                        }
                    } else {
                        outliers.push(p);
                        self.edge[index as usize] = SEGMENT_OUTLIER_PX;
                    }
                } else {
                    self.pixels.push(p);
                    self.edge[index as usize] = EDGE_PIXEL;
                    if self.pixels.len() as i64 - last_checked as i64 >= min_len as i64 {
                        if local_init {
                            self.segments[ls].skip_positions(&self.pixels);
                        } else {
                            local_init = true;
                            self.segments[ls].init(&self.pixels, last_checked);
                        }
                        let err = self.segments[ls].fit_error(&self.pixels);
                        if err < fit_th {
                            segment = true;
                            for i in last_checked..last_checked + min_len {
                                let k = self.idx(self.pixels[i as usize]);
                                self.edge[k] = SEGMENT_INLIER_PX;
                            }
                        } else {
                            last_checked += SKIP_EDGE_PT;
                        }
                    }
                }
                grad_dir = gr.dir[index as usize];
            }

            if first_branch && self.edge[self.idx(anchor)] != SEGMENT_INLIER_PX {
                initial.clear();
                let n_el = (self.pixels.len() as i32 - initial_idx).min(min_len - 1);
                let mut i = initial_idx + n_el - 1;
                while i >= initial_idx {
                    let q = self.pixels[i as usize];
                    let e = self.edge[self.idx(q)];
                    if e == SEGMENT_INLIER_PX || e == JUNCTION_PX {
                        break;
                    }
                    initial.push(q);
                    i -= 1;
                }
            }

            if segment {
                if !outliers.is_empty() && (add_first || !self.segments[ls].sorted) {
                    let s = &mut self.segments[ls];
                    let del = if add_first { s.last_px } else { s.first_px };
                    s.remove_last_px(add_first);
                    let k = self.idx(del);
                    self.edge[k] = NO_EDGE_PIXEL;
                    let lastp = self.pixels.pop().unwrap();
                    outliers.insert(0, lastp);
                    if !add_first && self.segments[ls].first_px == anchor {
                        self.segments[ls].second_ext = true;
                    }
                }

                if outliers.len() > MAX_OUTLIERS_TH {
                    for &o in &outliers {
                        let k = self.idx(o);
                        self.edge[k] = NO_EDGE_PIXEL;
                    }
                    let predicted = if gr.dir[index as usize] == EDGE_HORIZONTAL {
                        if last.x < p.x { RIGHT } else { LEFT }
                    } else if last.y < p.y {
                        DOWN
                    } else {
                        UP
                    };
                    pop = false;
                    let lastp = self.pixels[self.pixels.len() - 1];
                    let b = &mut self.stack[bi];
                    b.direction = predicted;
                    b.px = p;
                    b.first_side = true;
                    b.pixels.clear();
                    b.pixels.push(lastp);
                    b.pixels.extend_from_slice(&outliers);
                }

                let was_extended = self.segments[ls].first_ext;
                if (outliers.len() > MAX_OUTLIERS_TH || overwritten) && !was_extended && self.par.treat_junctions
                    && self.can_extend(ls, true, &mut ext)
                {
                    let dir = direction_from_line_eq(&self.segments[ls].eq);
                    let ex = std::mem::take(&mut ext);
                    self.add_junction_pixels(&ex, ls, add_first);
                    let tail = ex[ex.len() - 1];
                    ext = ex;
                    if pop {
                        pop = false;
                        let b = &mut self.stack[bi];
                        b.direction = dir;
                        b.px = tail;
                        b.first_side = true;
                        b.pixels.clear();
                    } else {
                        self.stack.push(Branch { direction: dir, px: tail, first_side: true, pixels: Vec::new() });
                    }
                } else {
                    self.segments[ls].first_ext = true;
                    let was_extended = self.segments[ls].second_ext;
                    if !was_extended && self.segments[ls].first_px == anchor {
                        let opp = inverse_direction(direction_from_line_eq(&self.segments[ls].eq));
                        self.segments[ls].second_ext = true;
                        if pop {
                            pop = false;
                            let b = &mut self.stack[bi];
                            b.direction = opp;
                            b.px = anchor;
                            b.first_side = false;
                            b.pixels.clear();
                        } else {
                            self.stack.push(Branch { direction: opp, px: anchor, first_side: false, pixels: Vec::new() });
                        }
                    } else if !was_extended && self.par.treat_junctions && self.can_extend(ls, false, &mut ext) {
                        let ex = std::mem::take(&mut ext);
                        self.add_junction_pixels(&ex, ls, false);
                        let tail = ex[ex.len() - 1];
                        ext = ex;
                        let opp = inverse_direction(direction_from_line_eq(&self.segments[ls].eq));
                        if pop {
                            pop = false;
                            let b = &mut self.stack[bi];
                            b.direction = opp;
                            b.px = tail;
                            b.first_side = false;
                            b.pixels.clear();
                        } else {
                            self.stack.push(Branch { direction: opp, px: tail, first_side: false, pixels: Vec::new() });
                        }
                    } else {
                        self.segments[ls].second_ext = true;
                        self.segments[ls].finish();
                        self.segments.push(Seg::new());
                        ls = self.segments.len() - 1;
                        segment = false;
                    }
                }
            }

            if pop {
                self.stack.pop();
            }
            first_branch = false;
            ext.clear();
        }
        self.segments.pop();
    }

    fn draw_both_ways(&mut self, direction: u8, anchor: Px) {
        let k = self.idx(anchor);
        self.edge[k] = ANCHOR_PIXEL;
        let mut anchor_pixels: Vec<Px> = Vec::new();
        self.stack.push(Branch { direction, px: anchor, first_side: true, pixels: Vec::new() });
        self.pixels.push(anchor);
        self.draw_tree(anchor, &mut anchor_pixels, true);
        let opp = inverse_direction(direction);
        self.stack.push(Branch { direction: opp, px: anchor, first_side: true, pixels: anchor_pixels.clone() });
        self.draw_tree(anchor, &mut anchor_pixels, false);
    }
}

fn seg_angle(s: &[f32; 4]) -> f32 {
    if s[2] > s[0] { (s[3] - s[1]).atan2(s[2] - s[0]) } else { (s[1] - s[3]).atan2(s[0] - s[2]) }
}

fn seg_length(s: &[f32; 4]) -> f32 {
    let (dx, dy) = (s[0] - s[2], s[1] - s[3]);
    (dx * dx + dy * dy).sqrt()
}

#[inline(always)]
fn lerp(s: f32, e: f32, t: f32) -> f32 {
    s + (e - s) * t
}

/// Segments (x0, y0, x1, y1) of an 8-bit grey picture of w by h pixels (row-major), already blurred
/// as the caller wants, and their salience (with validation: the pixels whose gradient agrees with
/// the segment's direction), in the order ELSED gives them.
pub fn detect(img: &[u8], w: usize, h: usize, par: &Params) -> (Vec<[f32; 4]>, Vec<f32>) {
    if w == 0 || h == 0 {
        return (Vec::new(), Vec::new());
    }
    let gr = Grad::new(img, w, h, par.gradient_threshold);
    let (wi, hi) = (gr.w, gr.h);

    // anchors: local maxima of the gradient across the edge, every scan_interval-th row and column
    let mut anchors: Vec<Px> = Vec::new();
    let mut th = par.anchor_threshold;
    loop {
        let th_zero = th == 0;
        anchors.clear();
        let mut x = 1;
        while x < wi - 1 {
            let mut y = 1;
            while y < hi - 1 {
                let i = (y * wi + x) as usize;
                let g = gr.g[i] as i32;
                if g != 0 {
                    let ok = if gr.dir[i] == EDGE_HORIZONTAL {
                        g >= gr.g[i - w] as i32 + th as i32 && g >= gr.g[i + w] as i32 + th as i32
                    } else {
                        g >= gr.g[i - 1] as i32 + th as i32 && g >= gr.g[i + 1] as i32 + th as i32
                    };
                    if ok {
                        anchors.push(px(x, y));
                    }
                }
                y += par.scan_interval;
            }
            x += par.scan_interval;
        }
        if anchors.is_empty() {
            th /= 2;
        }
        if !(anchors.is_empty() && !th_zero) {
            break;
        }
    }

    let mut dr = Drawer {
        gr: &gr,
        par,
        edge: vec![0u8; w * h],
        pixels: Vec::with_capacity(w * h / 4),
        segments: Vec::with_capacity(w / 2),
        stack: Vec::with_capacity(100),
    };
    for &a in &anchors {
        let k = dr.idx(a);
        if dr.edge[k] != 0 {
            continue;
        }
        let d = if gr.dir[k] == EDGE_HORIZONTAL { RIGHT } else { DOWN };
        dr.draw_both_ways(d, a);
    }

    // validation: most pixels of a segment must have a gradient across it, to validation_th
    let mut segs = Vec::with_capacity(dr.segments.len());
    let mut sal = Vec::with_capacity(dr.segments.len());
    for seg in &dr.segments {
        let s = seg.endpoints;
        let (valid, salience) = if par.validate {
            if seg.n < 2 {
                (false, 0.0)
            } else {
                let mut theta = seg_angle(&s) as f64 + FRAC_PI_2;
                while theta < 0.0 {
                    theta += PI;
                }
                while theta >= PI {
                    theta -= PI;
                }
                let mut l = [s[1] * 1.0 - 1.0 * s[3], 1.0 * s[2] - s[0] * 1.0, s[0] * s[3] - s[1] * s[2]];
                let ia = 1.0f32 / (l[0] * l[0] + l[1] * l[1]).sqrt();
                for v in l.iter_mut() {
                    *v *= ia;
                }
                let ntrim = (5.0f64).min(seg.n as f64 * 0.1) as i32;
                let (fp, lp) = (seg.first_px, seg.last_px);
                let (mut inl, mut out) = (0i32, 0i32);
                for i in seg.first_idx..=seg.last_idx {
                    let q = dr.pixels[i as usize];
                    if dr.edge[(q.y * wi + q.x) as usize] != SEGMENT_INLIER_PX {
                        continue;
                    }
                    let dist = if seg.horizontal {
                        (q.x - lp.x).abs().min((q.x - fp.x).abs())
                    } else {
                        (q.y - lp.y).abs().min((q.y - fp.y).abs())
                    };
                    if dist < ntrim {
                        continue;
                    }
                    let (qx, qy) = (q.x as f32, q.y as f32);
                    let dot = 0.0f32 + qx * l[0] + qy * l[1] + 1.0 * l[2];
                    let (ppx, ppy) = (qx - l[0] * dot, qy - l[1] * dot);
                    if ppx.is_nan() || ppy.is_nan() {
                        continue;
                    }
                    let x0 = (if ppx < 0.0 { 0 } else { ppx as i32 }).min(wi - 1);
                    let y0 = (if ppy < 0.0 { 0 } else { ppy as i32 }).min(hi - 1);
                    let x1 = ((ppx + 1.0) as i32).clamp(0, wi - 1);
                    let y1 = ((ppy + 1.0) as i32).clamp(0, hi - 1);
                    let tx = ppx - (ppx as i32) as f32;
                    let ty = ppy - (ppy as i32) as f32;
                    let at = |v: &Vec<i16>, x: i32, y: i32| v[(y * wi + x) as usize] as f32;
                    let ldx = lerp(lerp(at(&gr.dx, x0, y0), at(&gr.dx, x1, y0), tx), lerp(at(&gr.dx, x0, y1), at(&gr.dx, x1, y1), tx), ty);
                    let ldy = lerp(lerp(at(&gr.dy, x0, y0), at(&gr.dy, x1, y0), tx), lerp(at(&gr.dy, x0, y1), at(&gr.dy, x1, y1), tx), ty);
                    let mut angle = ldy.atan2(ldx) as f64;
                    if angle < 0.0 {
                        angle += PI;
                    }
                    if angle >= PI {
                        angle -= PI;
                    }
                    if circular_dist(theta, angle, PI) > par.validation_th {
                        out += 1;
                    } else {
                        inl += 1;
                    }
                }
                (inl > out, inl as f32)
            }
        } else {
            (true, seg_length(&s))
        };
        if valid {
            segs.push(s);
            sal.push(salience);
        }
    }
    (segs, sal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_square_gives_its_four_sides() {
        let (w, h) = (120usize, 100usize);
        // a bright rectangle with soft edges (a hard step has two equal gradient ridges, and ELSED,
        // like the original, then follows one side only)
        let soft = |v: f64, lo: f64, hi: f64| ((v - lo + 0.5).clamp(0.0, 3.0) / 3.0).min((hi - v + 0.5).clamp(0.0, 3.0) / 3.0);
        let mut img = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                img[y * w + x] = (40.0 + 160.0 * soft(x as f64, 30.0, 90.0).min(soft(y as f64, 30.0, 70.0))) as u8;
            }
        }
        let (segs, _) = detect(&img, w, h, &Params::default());
        assert_eq!(segs.len(), 4, "{segs:?}");
        for s in &segs {
            let level = (s[1] - s[3]).abs() < 1.0;
            let upright = (s[0] - s[2]).abs() < 1.0;
            assert!(level || upright, "{s:?}");
        }
    }
}
