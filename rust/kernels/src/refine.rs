//! lines.refine: every segment measured again on the full picture (sub-pixel edge points along it,
//! a robust straight-line fit, two passes) and split where it jumps from one texel row to the next.
//! Written in numpy's order and precision (the edge weights are float32, as in Python).

use crate::num::{median, pairwise, pymax};

pub struct Gray<'a> {
    pub px: &'a [f32],
    pub w: usize,
    pub h: usize,
}

impl Gray<'_> {
    #[inline(always)]
    fn sample(&self, x: f32, y: f32) -> f32 {
        sample(self.px, self.w, self.h, x, y)
    }
}

/// cv2.remap(INTER_LINEAR, BORDER_REPLICATE) of a float32 image at one point. OpenCV 5 interpolates
/// along x, then y, each as an FMA in float32 (checked against cv2.remap: bit-identical).
#[inline(always)]
pub fn sample(px: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let fx = x.floor();
    let fy = y.floor();
    let a = x - fx;
    let b = y - fy;
    let (wi, hi) = (w as i64, h as i64);
    let x0 = fx as i64;
    let y0 = fy as i64;
    let cx = |v: i64| v.clamp(0, wi - 1) as usize;
    let cy = |v: i64| v.clamp(0, hi - 1) as usize;
    let (xa, xb, ya, yb) = (cx(x0), cx(x0 + 1), cy(y0), cy(y0 + 1));
    let p00 = px[ya * w + xa];
    let p01 = px[ya * w + xb];
    let p10 = px[yb * w + xa];
    let p11 = px[yb * w + xb];
    let v0 = a.mul_add(p01 - p00, p00);
    let v1 = a.mul_add(p11 - p10, p10);
    b.mul_add(v1 - v0, v0)
}

struct EdgePoints {
    t: Vec<f64>,
    s: Vec<f64>,
    w: Vec<f32>,
    u: [f64; 2],
    n: [f64; 2],
    len: f64,
}

/// numpy's arange length: ceil((stop - start) / step)
fn arange_len(start: f64, stop: f64, step: f64) -> usize {
    let l = ((stop - start) / step).ceil();
    if l > 0.0 { l as usize } else { 0 }
}

fn edge_points(g: &Gray, p1: [f64; 2], p2: [f64; 2], half: f64, step: f64) -> Option<EdgePoints> {
    let d = [p2[0] - p1[0], p2[1] - p1[1]];
    let len = d[0].hypot(d[1]);
    let u = [d[0] / len, d[1] / len];
    let n = [-u[1], u[0]];
    let nt = arange_len(1.0, len - 0.99, 1.0);
    if nt < 6 {
        return None;
    }
    let ns = arange_len(-half, half + 1e-6, step);
    let s0 = -half;
    let sdelta = (s0 + step) - s0;
    let s: Vec<f64> = (0..ns).map(|i| if i == 0 { s0 } else { s0 + i as f64 * sdelta }).collect();
    let tdelta = (1.0 + 1.0) - 1.0;
    let t: Vec<f64> = (0..nt).map(|i| if i == 0 { 1.0 } else { 1.0 + i as f64 * tdelta }).collect();
    let ng = ns - 1;
    // profiles across the line, and their differences (float32, as cv2.remap and np.diff give them)
    let mut gd = vec![0f32; nt * ng];
    let mut prof = vec![0f32; ns];
    for (r, &tr) in t.iter().enumerate() {
        for (c, &sc) in s.iter().enumerate() {
            let x = ((p1[0] + tr * u[0]) + sc * n[0]) as f32;
            let y = ((p1[1] + tr * u[1]) + sc * n[1]) as f32;
            prof[c] = g.sample(x, y);
        }
        for c in 0..ng {
            gd[r * ng + c] = prof[c + 1] - prof[c];
        }
    }
    let sc: Vec<f64> = (0..ng).map(|c| (s[c] + s[c + 1]) / 2.0).collect();
    let total = pairwise(&gd);
    let pol: f32 = if total > 0.0 { 1.0 } else if total < 0.0 { -1.0 } else { total };
    let mut tt = Vec::with_capacity(nt);
    let mut pos = Vec::with_capacity(nt);
    let mut wt = Vec::with_capacity(nt);
    let mut wrow = vec![0f32; ng];
    let mut wsc = vec![0f64; ng];
    for r in 0..nt {
        for c in 0..ng {
            let v = gd[r * ng + c] * pol;
            let v = if v > 0.0 || v.is_nan() { v } else { 0.0 };
            wrow[c] = v * v;
            wsc[c] = wrow[c] as f64 * sc[c];
        }
        let tot = pairwise(&wrow);
        if tot > 1e-6f32 {
            tt.push(t[r]);
            pos.push(pairwise(&wsc) / tot as f64);
            wt.push(tot.sqrt());
        }
    }
    if tt.len() < 6 {
        return None;
    }
    Some(EdgePoints { t: tt, s: pos, w: wt, u, n, len })
}

/// lines._fit without the slope error (refine and _step do not use it): a, b, sig.
fn fit(t: &[f64], s: &[f64], w: &[f32]) -> (f64, f64, f64) {
    let n = t.len();
    let mut ww64 = vec![0f64; n];
    let (mut a, mut b, mut sig) = (0.0, 0.0, 0.0);
    let mut r = vec![0f64; n];
    let mut tmp = vec![0f64; n];
    for it in 0..3 {
        // first round: the weights are float32, and so is their sum
        let wsum = if it == 0 { pairwise(w) as f64 } else { pairwise(&ww64) };
        let wv = |i: usize| if it == 0 { w[i] as f64 } else { ww64[i] };
        for i in 0..n {
            tmp[i] = wv(i) * t[i];
        }
        let tm = pairwise(&tmp) / wsum;
        for i in 0..n {
            tmp[i] = wv(i) * s[i];
        }
        let sm = pairwise(&tmp) / wsum;
        for i in 0..n {
            let d = t[i] - tm;
            tmp[i] = wv(i) * (d * d);
        }
        let stt = pairwise(&tmp);
        for i in 0..n {
            tmp[i] = (wv(i) * (t[i] - tm)) * (s[i] - sm);
        }
        b = pairwise(&tmp) / pymax(stt, 1e-9);
        a = sm - b * tm;
        for i in 0..n {
            r[i] = (s[i] - a) - b * t[i];
            tmp[i] = r[i].abs();
        }
        sig = pymax(1.4826 * median(&tmp), 0.05);
        let c = 2.5 * sig;
        for i in 0..n {
            let q = r[i] / c;
            ww64[i] = w[i] as f64 / (1.0 + q * q);
        }
    }
    (a, b, sig)
}

/// lines._step: the index where the edge jumps to the next texel row, or None.
fn step(t: &[f64], s: &[f64], w: &[f32], min_part: usize) -> Option<usize> {
    let n = t.len();
    if n < 2 * min_part {
        return None;
    }
    let (a, b, _) = fit(t, s, w);
    let wsum = pairwise(w) as f64;
    let tmp: Vec<f64> = (0..n).map(|i| {
        let r = (s[i] - a) - b * t[i];
        (r * r) * w[i] as f64
    }).collect();
    let base = pairwise(&tmp) / wsum;
    let tw: Vec<f64> = (0..n).map(|i| t[i] * w[i] as f64).collect();
    let sw: Vec<f64> = (0..n).map(|i| s[i] * w[i] as f64).collect();
    let mut best: Option<(f64, usize, f64)> = None;
    let mut tc = vec![0f64; n];
    let mut sc = vec![0f64; n];
    let mut wtc = vec![0f64; n];
    let mut q = vec![0f64; n];
    let mut k = min_part;
    while k < n - min_part + 1 {
        let wl = pairwise(&w[..k]) as f64;
        let wr = pairwise(&w[k..]) as f64;
        let tl = pairwise(&tw[..k]) / wl;
        let tr = pairwise(&tw[k..]) / wr;
        let sl = pairwise(&sw[..k]) / wl;
        let sr = pairwise(&sw[k..]) / wr;
        for i in 0..n {
            let (tm, sm) = if i < k { (tl, sl) } else { (tr, sr) };
            tc[i] = t[i] - tm;
            sc[i] = s[i] - sm;
            wtc[i] = w[i] as f64 * tc[i];
        }
        for i in 0..n {
            q[i] = wtc[i] * sc[i];
        }
        let num = pairwise(&q);
        for i in 0..n {
            q[i] = wtc[i] * tc[i];
        }
        let bb = num / pymax(pairwise(&q), 1e-9);
        for i in 0..n {
            let d = sc[i] - bb * tc[i];
            q[i] = (d * d) * w[i] as f64;
        }
        let res = pairwise(&q) / wsum;
        let jump = (sr - sl) - bb * (tr - tl);
        if best.is_none() || res < best.unwrap().0 {
            best = Some((res, k, jump));
        }
        k += 2;
    }
    let (res, k, jump) = best?;
    if res < 0.35 * base && jump.abs() > 0.4 { Some(k) } else { None }
}

/// refine for all segments: points (x, y) and weights of every measured piece, in order.
pub fn refine(g: &Gray, segs: &[[f64; 4]]) -> Vec<(Vec<[f64; 2]>, Vec<f32>)> {
    let mut out = Vec::new();
    for sg in segs {
        let mut p1 = [sg[0], sg[1]];
        let mut p2 = [sg[2], sg[3]];
        let mut pts: Option<(Vec<[f64; 2]>, Vec<f32>)> = None;
        for half in [2.5f64, 1.25] {
            let Some(e) = edge_points(g, p1, p2, half, half / 5.0) else {
                pts = None;
                break;
            };
            let (a, b, sig) = fit(&e.t, &e.s, &e.w);
            if sig > 0.8 || b.abs() > 0.2 {
                pts = None;
                break;
            }
            let q1 = [p1[0] + a * e.n[0], p1[1] + a * e.n[1]];
            let ab = a + b * e.len;
            let q2 = [(p1[0] + e.len * e.u[0]) + ab * e.n[0], (p1[1] + e.len * e.u[1]) + ab * e.n[1]];
            let lim = 3.0 * sig + 0.25;
            let mut pp = Vec::new();
            let mut pw = Vec::new();
            for i in 0..e.t.len() {
                if ((e.s[i] - a) - b * e.t[i]).abs() < lim {
                    pp.push([(p1[0] + e.t[i] * e.u[0]) + e.s[i] * e.n[0], (p1[1] + e.t[i] * e.u[1]) + e.s[i] * e.n[1]]);
                    pw.push(e.w[i]);
                }
            }
            pts = Some((pp, pw));
            p1 = q1;
            p2 = q2;
        }
        let Some((pp, pw)) = pts else { continue };
        if pw.len() < 6 {
            continue;
        }
        let d = [p2[0] - p1[0], p2[1] - p1[1]];
        let l = d[0].hypot(d[1]);
        let u = [d[0] / l, d[1] / l];
        let nn = [-u[1], u[0]];
        // (pts - p1) @ u: numpy's matmul (OpenBLAS) rounds this as fma(x, u0, y * u1)
        let along: Vec<f64> = pp.iter().map(|p| (p[0] - p1[0]).mul_add(u[0], (p[1] - p1[1]) * u[1])).collect();
        let across: Vec<f64> = pp.iter().map(|p| (p[0] - p1[0]).mul_add(nn[0], (p[1] - p1[1]) * nn[1])).collect();
        let mut parts: Vec<Vec<usize>> = vec![(0..pp.len()).collect()];
        for _ in 0..2 {
            let mut new = Vec::new();
            for idx in parts {
                let ta: Vec<f64> = idx.iter().map(|&i| along[i]).collect();
                let sa: Vec<f64> = idx.iter().map(|&i| across[i]).collect();
                let wa: Vec<f32> = idx.iter().map(|&i| pw[i]).collect();
                match step(&ta, &sa, &wa, 14) {
                    None => new.push(idx),
                    Some(k) => {
                        new.push(idx[..k].to_vec());
                        new.push(idx[k..].to_vec());
                    }
                }
            }
            parts = new;
        }
        for idx in parts {
            if idx.len() >= 12 {
                out.push((idx.iter().map(|&i| pp[i]).collect(), idx.iter().map(|&i| pw[i]).collect()));
            }
        }
    }
    out
}
