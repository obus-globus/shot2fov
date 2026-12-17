//! The line fit of estimate.py: score of yaw/pitch hypotheses, the coarse grid plus Nelder-Mead per
//! FOV (the "profile"), and the residuals and finite-difference Jacobian for least_squares.
//! Every operation is written in numpy's order, so that the results can be bit-identical.

use crate::num::pairwise_map;

pub struct Lines {
    pub mx: Vec<f64>,
    pub my: Vec<f64>,
    pub ux: Vec<f64>,
    pub uy: Vec<f64>,
    pub w: Vec<f64>,
    pub sd: Vec<f64>,
}

/// axes_in_camera for one yaw and pitch: row k = world axis k in camera coordinates.
#[inline]
pub fn axes(yaw: f64, pitch: f64) -> [[f64; 3]; 3] {
    let (cy, sy, cp, sp) = (yaw.cos(), yaw.sin(), pitch.cos(), pitch.sin());
    [[cy, -sy * sp, sy * cp], [0.0, cp, sp], [-sy, -cy * sp, cy * cp]]
}

impl Lines {
    pub fn len(&self) -> usize {
        self.mx.len()
    }

    /// Lines._tangent for one hypothesis, axis d, line i (roll as in numpy: cr = cos(roll), sr = sin(roll)).
    #[inline(always)]
    fn tangent(&self, d: &[f64; 3], f: f64, cr: f64, sr: f64, i: usize) -> f64 {
        let dx = cr * d[0] - sr * d[1];
        let dy = sr * d[0] + cr * d[1];
        let rx = self.mx[i] / f;
        let ry = self.my[i] / f;
        let vx = dx - rx * d[2];
        let vy = dy - ry * d[2];
        let cross = self.ux[i] * vy - self.uy[i] * vx;
        let dot = self.ux[i] * vx + self.uy[i] * vy;
        cross / if dot.abs() < 1e-12 { 1e-12 } else { dot }
    }

    /// Lines.score_axes for one hypothesis.
    pub fn score_one(&self, a: &[[f64; 3]; 3], f: f64, sigma: f64) -> f64 {
        let (cr, sr) = (0.0f64.cos(), 0.0f64.sin());
        let mut term = |i: usize| {
            let mut m = self.tangent(&a[0], f, cr, sr, i).abs();
            for k in 1..3 {
                let t = self.tangent(&a[k], f, cr, sr, i).abs();
                // np.minimum: keeps a NaN, else the smaller
                if !(m <= t || m.is_nan()) {
                    m = t;
                }
            }
            let x = m.atan() / sigma;
            self.w[i] * (-0.5 * (x * x)).exp()
        };
        pairwise_map(self.len(), &mut term)
    }

    /// The same score, not bit-identical: branch-free atan and exp (Cephes polynomials, about 1e-16
    /// relative) and eight plain running sums, so that LLVM vectorises the loop over lines (AVX2).
    pub fn score_fast(&self, a: &[[f64; 3]; 3], f: f64, sigma: f64) -> f64 {
        let n = self.len();
        let inv_f = 1.0 / f;
        let c = -0.5 / (sigma * sigma);
        let (mx, my, ux, uy, w) = (&self.mx[..n], &self.my[..n], &self.ux[..n], &self.uy[..n], &self.w[..n]);
        // simple loops over the lines, one step each, so that each is vectorised on its own
        let mut m = vec![f64::INFINITY; n];
        for d in a {
            for i in 0..n {
                let rx = mx[i] * inv_f;
                let ry = my[i] * inv_f;
                let vx = d[0] - rx * d[2];
                let vy = d[1] - ry * d[2];
                let cross = ux[i] * vy - uy[i] * vx;
                let dot = ux[i] * vx + uy[i] * vy;
                let dd = if dot.abs() < 1e-12 { 1e-12 } else { dot };
                let t = (cross / dd).abs();
                m[i] = if t < m[i] { t } else { m[i] };
            }
        }
        for v in m.iter_mut() {
            *v = atan_pos(*v);
        }
        for v in m.iter_mut() {
            *v = exp_neg(c * *v * *v);
        }
        let mut acc = [0.0f64; 8];
        let full = n - n % 8;
        for i in (0..full).step_by(8) {
            for j in 0..8 {
                acc[j] += w[i + j] * m[i + j];
            }
        }
        let mut res = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        for i in full..n {
            res += w[i] * m[i];
        }
        res
    }

    /// Lines.residuals: per line the angle to the nearest vanishing point over its sd, and which axis.
    pub fn residuals(&self, x: &[f64], r: &mut [f64], k: &mut [i64]) {
        let a = axes(x[0], x[1]);
        let f = x[2].exp();
        let roll = if x.len() > 3 { x[3] } else { 0.0 };
        let (cr, sr) = (roll.cos(), roll.sin());
        for i in 0..self.len() {
            let mut best = 0usize;
            let mut bv = self.tangent(&a[0], f, cr, sr, i).atan();
            let mut ba = bv.abs();
            for kk in 1..3 {
                let v = self.tangent(&a[kk], f, cr, sr, i).atan();
                // argmin: first occurrence of the smallest, a NaN wins
                if !ba.is_nan() && (v.abs() < ba || v.is_nan()) {
                    best = kk;
                    bv = v;
                    ba = v.abs();
                }
            }
            r[i] = bv / self.sd[i];
            k[i] = best as i64;
        }
    }

    /// scipy's approx_derivative(method='2-point') of residuals, with bounds, as least_squares takes it.
    /// jac is filled column by column (jac[j * m + i]), as approx_derivative fills its transpose.
    pub fn jacobian(&self, x0: &[f64], lb: &[f64], ub: &[f64], jac: &mut [f64]) {
        let n = x0.len();
        let m = self.len();
        let mut f0 = vec![0.0; m];
        let mut kk = vec![0i64; m];
        self.residuals(x0, &mut f0, &mut kk);
        let rstep = f64::EPSILON.sqrt();
        let mut f1 = vec![0.0; m];
        let mut x = x0.to_vec();
        for j in 0..n {
            let sign = if x0[j] >= 0.0 { 1.0 } else { -1.0 };
            let mut h = rstep * sign * x0[j].abs().max(1.0);
            // _adjust_scheme_to_bounds, '1-sided', num_steps 1
            let lower = x0[j] - lb[j];
            let upper = ub[j] - x0[j];
            let xt = x0[j] + h;
            let violated = xt < lb[j] || xt > ub[j];
            let fitting = h.abs() <= lower.max(upper);
            if violated && fitting {
                h = -h;
            }
            if upper >= lower && !fitting {
                h = upper / 1.0;
            }
            if upper < lower && !fitting {
                h = -lower / 1.0;
            }
            x[j] = x0[j] + h;
            self.residuals(&x, &mut f1, &mut kk);
            let dx = (x0[j] + h) - x0[j];
            for i in 0..m {
                jac[j * m + i] = (f1[i] - f0[i]) / dx;
            }
            x[j] = x0[j];
        }
    }
}

/// atan(x) for x >= 0 (Cephes atan, branch-free).
#[inline(always)]
fn atan_pos(x: f64) -> f64 {
    const T3P8: f64 = 2.414_213_562_373_095_048_80;
    const MOREBITS: f64 = 6.123_233_995_736_765_886_130e-17;
    let big = x > T3P8;
    let mid = !big && x > 0.66;
    let xr = if big { -1.0 / x } else if mid { (x - 1.0) / (x + 1.0) } else { x };
    let y0 = if big { std::f64::consts::FRAC_PI_2 } else if mid { std::f64::consts::FRAC_PI_4 } else { 0.0 };
    let more = if big { MOREBITS } else if mid { 0.5 * MOREBITS } else { 0.0 };
    let z = xr * xr;
    let p = (((-8.750_608_600_031_904_122_785e-1 * z - 1.615_753_718_733_365_076_637e1) * z - 7.500_855_792_314_704_667_340e1) * z
        - 1.228_866_684_490_136_173_410e2) * z - 6.485_021_904_942_025_371_773e1;
    let q = ((((z + 2.485_846_490_142_306_297_962e1) * z + 1.650_270_098_316_988_542_046e2) * z + 4.328_810_604_912_902_668_951e2) * z
        + 4.853_903_996_359_136_964_868e2) * z + 1.945_506_571_482_613_964_425e2;
    let r = xr * (z * p / q) + xr;
    // atan(inf) = pi/2: -1/inf = -0 gives r = -0
    y0 + (r + more)
}

/// exp(x) for x <= 0 (Cephes exp, branch-free; 0 below -700).
#[inline(always)]
fn exp_neg(x: f64) -> f64 {
    let xc = if x < -700.0 { -700.0 } else { x };
    let px = (std::f64::consts::LOG2_E * xc + 0.5).floor();
    let mut r = xc - px * 6.931_457_519_531_25e-1;
    r -= px * 1.428_606_820_309_417_232_12e-6;
    let xx = r * r;
    let p = r * ((1.261_771_930_748_105_908_78e-4 * xx + 3.029_944_077_074_419_613_00e-2) * xx + 9.999_999_999_999_999_999_10e-1);
    let q = ((3.001_985_051_386_644_550_42e-6 * xx + 2.524_483_403_496_841_041_92e-3) * xx + 2.272_655_482_081_550_287_66e-1) * xx
        + 2.000_000_000_000_000_000_09e0;
    let e = 1.0 + 2.0 * (p / (q - p));
    // 2^px without a float-to-int conversion (AVX2 has none for 64 bits): px + 1023 sits in the low
    // mantissa bits of px + 1023 + 2^52
    let scale = f64::from_bits((px + (1023.0 + 4_503_599_627_370_496.0)).to_bits() << 52);
    if x < -700.0 { 0.0 } else { e * scale }
}

/// scipy's Nelder-Mead (non-adaptive, initial simplex x0, x0 + (0.01, 0), x0 + (0, 0.01), no bounds)
/// on -score. Returns (x, fun).
pub fn nelder_mead(fun: &mut impl FnMut(&[f64; 2]) -> f64, x0: [f64; 2], xatol: f64, fatol: f64) -> ([f64; 2], f64) {
    const N: usize = 2;
    let maxfun = 200 * N;
    let maxiter = 200 * N;
    let mut sim = [x0, [x0[0] + 0.01, x0[1] + 0.0], [x0[0] + 0.0, x0[1] + 0.01]];
    let mut fsim = [f64::INFINITY; 3];
    let mut ncalls = 0usize;
    let mut call = |x: &[f64; 2], ncalls: &mut usize| -> Option<f64> {
        if *ncalls >= maxfun {
            return None;
        }
        *ncalls += 1;
        Some(fun(x))
    };
    fn sort(sim: &mut [[f64; 2]; 3], fsim: &mut [f64; 3]) {
        // np.argsort of three values: insertion sort, stable (NaN last)
        let mut ind = [0usize, 1, 2];
        ind.sort_by(|&a, &b| fsim[a].partial_cmp(&fsim[b]).unwrap_or_else(|| fsim[a].is_nan().cmp(&fsim[b].is_nan())));
        let (s, f) = (*sim, *fsim);
        for (o, &i) in ind.iter().enumerate() {
            sim[o] = s[i];
            fsim[o] = f[i];
        }
    }
    for k in 0..=N {
        match call(&sim[k], &mut ncalls) {
            Some(v) => fsim[k] = v,
            None => break,
        }
    }
    sort(&mut sim, &mut fsim);
    let mut iterations = 1usize;
    while ncalls < maxfun && iterations < maxiter {
        let mut xmax: f64 = 0.0;
        let mut fmax: f64 = 0.0;
        let mut xnan = false;
        let mut fnan = false;
        for j in 1..=N {
            for c in 0..N {
                let v = (sim[j][c] - sim[0][c]).abs();
                xnan |= v.is_nan();
                if v > xmax {
                    xmax = v;
                }
            }
            let v = (fsim[0] - fsim[j]).abs();
            fnan |= v.is_nan();
            if v > fmax {
                fmax = v;
            }
        }
        if !xnan && xmax <= xatol && !fnan && fmax <= fatol {
            break;
        }
        // one iteration; a None (too many calls) ends it where Python's exception would
        'iter: {
            let mut xbar = [0.0; 2];
            for c in 0..N {
                xbar[c] = ((0.0 + sim[0][c]) + sim[1][c]) / N as f64;
            }
            let last = sim[N];
            let xr = [2.0 * xbar[0] - 1.0 * last[0], 2.0 * xbar[1] - 1.0 * last[1]];
            let Some(fxr) = call(&xr, &mut ncalls) else { break 'iter };
            let mut doshrink = false;
            if fxr < fsim[0] {
                let xe = [3.0 * xbar[0] - 2.0 * last[0], 3.0 * xbar[1] - 2.0 * last[1]];
                let Some(fxe) = call(&xe, &mut ncalls) else { break 'iter };
                if fxe < fxr {
                    sim[N] = xe;
                    fsim[N] = fxe;
                } else {
                    sim[N] = xr;
                    fsim[N] = fxr;
                }
            } else if fxr < fsim[N - 1] {
                sim[N] = xr;
                fsim[N] = fxr;
            } else {
                if fxr < fsim[N] {
                    let xc = [1.5 * xbar[0] - 0.5 * last[0], 1.5 * xbar[1] - 0.5 * last[1]];
                    let Some(fxc) = call(&xc, &mut ncalls) else { break 'iter };
                    if fxc <= fxr {
                        sim[N] = xc;
                        fsim[N] = fxc;
                    } else {
                        doshrink = true;
                    }
                } else {
                    let xcc = [0.5 * xbar[0] + 0.5 * last[0], 0.5 * xbar[1] + 0.5 * last[1]];
                    let Some(fxcc) = call(&xcc, &mut ncalls) else { break 'iter };
                    if fxcc < fsim[N] {
                        sim[N] = xcc;
                        fsim[N] = fxcc;
                    } else {
                        doshrink = true;
                    }
                }
                if doshrink {
                    for j in 1..=N {
                        sim[j] = [sim[0][0] + 0.5 * (sim[j][0] - sim[0][0]), sim[0][1] + 0.5 * (sim[j][1] - sim[0][1])];
                        let Some(v) = call(&sim[j], &mut ncalls) else { break 'iter };
                        fsim[j] = v;
                    }
                }
            }
            iterations += 1;
        }
        sort(&mut sim, &mut fsim);
    }
    let fval = fsim.iter().cloned().fold(f64::INFINITY, f64::min);
    (sim[0], fval)
}

/// from_lines' first part (fast: score_fast instead of the bit-identical score): for every f, the coarse grid score (sigma_coarse), the three best grid
/// points, Nelder-Mead from each (sigma), and the best. Returns rows (yaw, pitch, score).
pub fn profile(l: &Lines, grid: &[[[f64; 3]; 3]], gy: &[f64], gp: &[f64], fs: &[f64], sigma_coarse: f64, sigma: f64, fast: bool) -> Vec<[f64; 3]> {
    let score = |a: &[[f64; 3]; 3], f: f64, s: f64| if fast { l.score_fast(a, f, s) } else { l.score_one(a, f, s) };
    let mut out = Vec::with_capacity(fs.len());
    let mut coarse = vec![0.0; grid.len()];
    for &f in fs {
        for (h, a) in grid.iter().enumerate() {
            coarse[h] = score(a, f, sigma_coarse);
        }
        // np.argsort(-coarse)[:3]; ties by index
        let mut idx: Vec<usize> = (0..grid.len()).collect();
        idx.sort_by(|&a, &b| (-coarse[a]).partial_cmp(&-coarse[b]).unwrap().then(a.cmp(&b)));
        let mut best: Option<[f64; 3]> = None;
        for &k in &idx[..3.min(idx.len())] {
            let x0 = [gy[k], gp[k]];
            let mut fun = |x: &[f64; 2]| -score(&axes(x[0], x[1]), f, sigma);
            let (x, fv) = nelder_mead(&mut fun, x0, 2e-4, 1e-7);
            if best.is_none() || -fv > best.unwrap()[2] {
                best = Some([x[0], x[1], -fv]);
            }
        }
        out.push(best.unwrap());
    }
    out
}
