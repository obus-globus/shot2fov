//! The residuals of the cube fit (cubes._chamfer, cubes._residuals) for all cubes, and their 2-point
//! Jacobian as scipy's least_squares takes it. Written in numpy's order; see num.rs and refine.rs for
//! how numpy and OpenCV round.

use crate::fit::axes;

pub const PX_SIGMA: f64 = 0.3;

/// signs of the 8 vertices; the 12 edges (vertex pairs); the 6 faces (axis, side) and their edges
const SIGNS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [-1.0, 1.0, 1.0],
    [1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0],
];

fn edges() -> Vec<(usize, usize)> {
    let mut out = vec![];
    for i in 0..8 {
        for j in i + 1..8 {
            let diff: f64 = (0..3).map(|k| (SIGNS[i][k] - SIGNS[j][k]).abs()).sum();
            if diff == 2.0 {
                out.push((i, j));
            }
        }
    }
    out
}

/// per face (in _FACES order: axis 0..3, side -1, 1) the mask of its 4 edges
fn face_edges(ed: &[(usize, usize)]) -> [u16; 6] {
    let mut out = [0u16; 6];
    let mut fi = 0;
    for k in 0..3 {
        for s in [-1.0, 1.0] {
            for (e, &(i, j)) in ed.iter().enumerate() {
                let ax = (0..3).find(|&a| SIGNS[i][a] != SIGNS[j][a]).unwrap();
                if ax != k && SIGNS[i][k] == s && SIGNS[j][k] == s {
                    out[fi] |= 1 << e;
                }
            }
            fi += 1;
        }
    }
    out
}

pub struct Blob {
    pub points: Vec<[f64; 2]>,
    pub root_w: Vec<f64>,
    pub sample: Vec<[f64; 2]>,
    pub dist: Vec<f32>,
    pub dw: usize,
    pub dh: usize,
    pub origin: [f64; 2],
}

/// the association of a fine fit, per blob: which points count (in order), and per edge its points
pub struct Assoc {
    pub keep: Vec<usize>,
    pub groups: Vec<(usize, Vec<usize>)>,
}

pub struct Cubes {
    pub blobs: Vec<Blob>,
    pub assoc: Vec<Assoc>,
    edges: Vec<(usize, usize)>,
    face_edges: [u16; 6],
}

/// one cube projected: the 12 edges' end points, and the mask of the visible ones; None behind the camera
type Proj = Option<([[f64; 2]; 8], u16)>;

impl Cubes {
    pub fn new(blobs: Vec<Blob>) -> Self {
        let ed = edges();
        let fe = face_edges(&ed);
        Cubes { blobs, assoc: vec![], edges: ed, face_edges: fe }
    }

    /// cubes.project for one cube from (yaw, pitch, log f, px, py, log z)
    fn project(&self, p: &[f64]) -> Proj {
        let a = axes(p[0], p[1]);
        let f = p[2].exp();
        // _CORNERS @ A: products with +-0.5 are exact, so the order does not matter
        let mut corners = [[0.0; 3]; 8];
        for v in 0..8 {
            for c in 0..3 {
                corners[v][c] = ((0.5 * SIGNS[v][0]) * a[0][c] + (0.5 * SIGNS[v][1]) * a[1][c]) + (0.5 * SIGNS[v][2]) * a[2][c];
            }
        }
        let z = p[5].exp();
        let cc = [p[3] * z / f, p[4] * z / f, z];
        let mut vis = 0u16;
        let mut fi = 0;
        for k in 0..3 {
            for s in [-1.0f64, 1.0] {
                let nrm = [s * a[k][0], s * a[k][1], s * a[k][2]];
                let dot = ((0.0 + nrm[0] * (cc[0] + 0.5 * nrm[0])) + nrm[1] * (cc[1] + 0.5 * nrm[1])) + nrm[2] * (cc[2] + 0.5 * nrm[2]);
                if dot < 0.0 {
                    vis |= self.face_edges[fi];
                }
                fi += 1;
            }
        }
        let mut pts = [[0.0; 2]; 8];
        for v in 0..8 {
            let vz = cc[2] + corners[v][2];
            if vz < 0.05 {
                return None;
            }
            pts[v] = [(f * (cc[0] + corners[v][0])) / vz, (f * (cc[1] + corners[v][1])) / vz];
        }
        Some((pts, vis))
    }

    fn edge(&self, pr: &[[f64; 2]; 8], e: usize) -> ([f64; 2], [f64; 2]) {
        let (i, j) = self.edges[e];
        (pr[i], pr[j])
    }

    /// cubes._chamfer of blob b
    fn chamfer(&self, p: &[f64], b: &Blob, out: &mut Vec<f64>) {
        const CAP: f64 = 15.0;
        const PER: usize = 16;
        let Some((pr, vis)) = self.project(p) else {
            out.extend(std::iter::repeat_n(CAP, 12 * PER + b.sample.len()));
            return;
        };
        let start = out.len();
        out.extend(std::iter::repeat_n(0.0, 12 * PER));
        let mut best = vec![CAP; b.sample.len()];
        let (ww, hh) = (b.dw as f64, b.dh as f64);
        let shown: Vec<usize> = (0..12).filter(|e| vis & (1 << e) != 0).collect();
        for &e in &shown {
            let (a, bb) = self.edge(&pr, e);
            for i in 0..PER {
                let t = (i as f64 + 0.5) / PER as f64;
                let q0 = (a[0] + t * (bb[0] - a[0])) - b.origin[0];
                let q1 = (a[1] + t * (bb[1] - a[1])) - b.origin[1];
                let inside = q0 >= 0.0 && q0 <= ww - 1.0 && q1 >= 0.0 && q1 <= hh - 1.0;
                let d = crate::refine::sample(&b.dist, b.dw, b.dh, q0 as f32, q1 as f32);
                // np.where(inside, np.minimum(d, cap), cap) in float32
                let v = if inside { if d.is_nan() || d <= CAP as f32 { d } else { CAP as f32 } } else { CAP as f32 };
                out[start + e * PER + i] = v as f64;
            }
            let d = [bb[0] - a[0], bb[1] - a[1]];
            let hl = d[0].hypot(d[1]);
            let l = if hl.is_nan() || hl >= 1e-9 { hl } else { 1e-9 };
            let u = [d[0] / l, d[1] / l];
            for (k, s) in b.sample.iter().enumerate() {
                let rel = [s[0] - a[0], s[1] - a[1]];
                // np.matmul of the stacked arrays rounds as fma(x, u0, y * u1)
                let tt = rel[0].mul_add(u[0], rel[1] * u[1]);
                let tt = if tt > 0.0 || tt.is_nan() { tt } else { 0.0 };
                let tt = if tt < l || tt.is_nan() { tt } else { l };
                let off = [rel[0] - tt * u[0], rel[1] - tt * u[1]];
                let dd = off[0].hypot(off[1]);
                // the min over edges, then np.minimum with best
                if dd < best[k] {
                    best[k] = dd;
                }
            }
        }
        out.extend(best);
    }

    /// cubes._residuals of blob b with association as
    fn fine(&self, p: &[f64], b: &Blob, a: &Assoc, out: &mut Vec<f64>) {
        let Some((pr, _)) = self.project(p) else {
            out.extend(std::iter::repeat_n(50.0, a.keep.len()));
            return;
        };
        let mut r = vec![0.0; b.points.len()];
        for (e, idx) in &a.groups {
            let (ae, be) = self.edge(&pr, *e);
            let d = [be[0] - ae[0], be[1] - ae[1]];
            let hl = d[0].hypot(d[1]);
            let l = if hl.is_nan() || hl >= 1e-9 { hl } else { 1e-9 };
            let n = [-d[1] / l, d[0] / l];
            for &k in idx {
                let q = [b.points[k][0] - ae[0], b.points[k][1] - ae[1]];
                // (pts - a) @ n: OpenBLAS gemv rounds as fma(x, n0, y * n1), one row as a plain dot
                r[k] = if idx.len() == 1 { q[0] * n[0] + q[1] * n[1] } else { q[0].mul_add(n[0], q[1] * n[1]) };
            }
        }
        for &k in &a.keep {
            out.push(r[k] * b.root_w[k] / PX_SIGMA);
        }
    }

    fn params(x: &[f64], i: usize) -> [f64; 6] {
        [x[0], x[1], x[2], x[3 + 3 * i], x[4 + 3 * i], x[5 + 3 * i]]
    }

    /// all residuals (chamfer or fine), cube after cube, and where each cube's part starts
    pub fn residuals(&self, x: &[f64], fine: bool) -> (Vec<f64>, Vec<usize>) {
        let mut out = Vec::new();
        let mut starts = Vec::with_capacity(self.blobs.len() + 1);
        for (i, b) in self.blobs.iter().enumerate() {
            starts.push(out.len());
            let p = Self::params(x, i);
            if fine {
                self.fine(&p, b, &self.assoc[i], &mut out);
            } else {
                self.chamfer(&p, b, &mut out);
            }
        }
        starts.push(out.len());
        (out, starts)
    }

    /// scipy's 2-point Jacobian within bounds; a cube's own parameters change only its own part,
    /// which alone is worked out again (as _PerCube does). Column-major (m * j + i).
    pub fn jacobian(&self, x0: &[f64], lb: &[f64], ub: &[f64], fine: bool) -> (Vec<f64>, usize) {
        let n = x0.len();
        let (f0, starts) = self.residuals(x0, fine);
        let m = f0.len();
        let mut jac = vec![0.0; m * n];
        let rstep = f64::EPSILON.sqrt();
        let mut x = x0.to_vec();
        let mut part = Vec::new();
        for j in 0..n {
            let sign = if x0[j] >= 0.0 { 1.0 } else { -1.0 };
            let mut h = rstep * sign * x0[j].abs().max(1.0);
            let lower = x0[j] - lb[j];
            let upper = ub[j] - x0[j];
            let xt = x0[j] + h;
            let fitting = h.abs() <= lower.max(upper);
            if (xt < lb[j] || xt > ub[j]) && fitting {
                h = -h;
            }
            if upper >= lower && !fitting {
                h = upper;
            }
            if upper < lower && !fitting {
                h = -lower;
            }
            x[j] = x0[j] + h;
            let dx = (x0[j] + h) - x0[j];
            let col = &mut jac[j * m..(j + 1) * m];
            if j >= 3 {
                let i = (j - 3) / 3;
                part.clear();
                let p = Self::params(&x, i);
                if fine {
                    self.fine(&p, &self.blobs[i], &self.assoc[i], &mut part);
                } else {
                    self.chamfer(&p, &self.blobs[i], &mut part);
                }
                // the other cubes' parts are unchanged: (f - f0) / dx = 0 / dx
                for r in 0..m {
                    col[r] = 0.0 / dx;
                }
                for (k, v) in part.iter().enumerate() {
                    let r = starts[i] + k;
                    col[r] = (v - f0[r]) / dx;
                }
            } else {
                let (f1, _) = self.residuals(&x, fine);
                for r in 0..m {
                    col[r] = (f1[r] - f0[r]) / dx;
                }
            }
            x[j] = x0[j];
        }
        (jac, m)
    }
}
