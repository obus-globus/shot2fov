//! scipy.optimize.least_squares(method='trf', tr_solver='exact') with bounds, a robust loss and a
//! fixed x_scale, ported step by step from scipy/optimize/_lsq/trf.py and common.py.
//! Not bit-identical: the SVD is Householder QR plus one-sided Jacobi here, LAPACK's gesdd there.

pub trait Problem {
    /// residuals at x
    fn fun(&mut self, x: &[f64]) -> Vec<f64>;
    /// Jacobian at x (f0 = fun(x)), column-major m x n
    fn jac(&mut self, x: &[f64], f0: &[f64]) -> Vec<f64>;
}

#[derive(Clone, Copy)]
pub enum Loss {
    Cauchy,
    SoftL1,
}

pub struct Solution {
    pub x: Vec<f64>,
    pub cost: f64,
    pub fun: Vec<f64>,
    pub jac: Vec<f64>, // column-major, scaled for the loss as scipy returns it
    pub m: usize,
    pub nfev: usize,
    pub status: i32, // as scipy: 0 max_nfev, 1 gtol, 2 ftol, 3 xtol, 4 ftol and xtol
}

const EPS: f64 = f64::EPSILON;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// rho (3 x m) of the loss, scaled by f_scale as scipy's construct_loss_function does
fn loss_rho(loss: Loss, f: &[f64], c: f64) -> [Vec<f64>; 3] {
    let m = f.len();
    let (mut r0, mut r1, mut r2) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    for i in 0..m {
        let z = (f[i] / c).powi(2);
        match loss {
            Loss::Cauchy => {
                r0[i] = z.ln_1p();
                let t = 1.0 + z;
                r1[i] = 1.0 / t;
                r2[i] = -1.0 / (t * t);
            }
            Loss::SoftL1 => {
                let t = 1.0 + z;
                r0[i] = 2.0 * (t.sqrt() - 1.0);
                r1[i] = 1.0 / t.sqrt();
                r2[i] = -0.5 * t.powf(-1.5);
            }
        }
        r0[i] *= c * c;
        r2[i] /= c * c;
    }
    [r0, r1, r2]
}

fn loss_cost(loss: Loss, f: &[f64], c: f64) -> f64 {
    let mut s = 0.0;
    for &fi in f {
        let z = (fi / c).powi(2);
        s += match loss {
            Loss::Cauchy => z.ln_1p(),
            Loss::SoftL1 => 2.0 * ((1.0 + z).sqrt() - 1.0),
        };
    }
    0.5 * c * c * s
}

/// scale_for_robust_loss_function: J rows and f scaled in place
fn scale_for_loss(j: &mut [f64], m: usize, n: usize, f: &mut [f64], rho: &[Vec<f64>; 3]) {
    for i in 0..m {
        let mut s = rho[1][i] + 2.0 * rho[2][i] * f[i] * f[i];
        if s < EPS {
            s = EPS;
        }
        let s = s.sqrt();
        f[i] *= rho[1][i] / s;
        for c in 0..n {
            j[c * m + i] *= s;
        }
    }
}

fn grad(j: &[f64], m: usize, n: usize, f: &[f64]) -> Vec<f64> {
    (0..n).map(|c| dot(&j[c * m..(c + 1) * m], f)).collect()
}

fn cl_scaling(x: &[f64], g: &[f64], lb: &[f64], ub: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let (mut v, mut dv) = (vec![1.0; n], vec![0.0; n]);
    for i in 0..n {
        if g[i] < 0.0 && ub[i].is_finite() {
            v[i] = ub[i] - x[i];
            dv[i] = -1.0;
        }
        if g[i] > 0.0 && lb[i].is_finite() {
            v[i] = x[i] - lb[i];
            dv[i] = 1.0;
        }
    }
    (v, dv)
}

fn make_strictly_feasible(x: &[f64], lb: &[f64], ub: &[f64], rstep: f64) -> Vec<f64> {
    let mut out = x.to_vec();
    for i in 0..x.len() {
        let (ld, ud) = (x[i] - lb[i], ub[i] - x[i]);
        let (lt, ut) = (rstep * lb[i].abs().max(1.0), rstep * ub[i].abs().max(1.0));
        let lower = if rstep == 0.0 { x[i] <= lb[i] } else { lb[i].is_finite() && ld <= ud.min(lt) };
        let upper = if rstep == 0.0 { x[i] >= ub[i] } else { ub[i].is_finite() && ud <= ld.min(ut) };
        if upper {
            out[i] = if rstep == 0.0 { next_toward(ub[i], lb[i]) } else { ub[i] - ut };
        } else if lower {
            out[i] = if rstep == 0.0 { next_toward(lb[i], ub[i]) } else { lb[i] + lt };
        }
        if out[i] < lb[i] || out[i] > ub[i] {
            out[i] = 0.5 * (lb[i] + ub[i]);
        }
    }
    out
}

fn next_toward(a: f64, b: f64) -> f64 {
    if a == b {
        b
    } else if (b > a) == (a >= 0.0) {
        f64::from_bits(if a == 0.0 { 1 } else { a.to_bits() + 1 })
    } else if a == 0.0 {
        -f64::from_bits(1)
    } else {
        f64::from_bits(a.to_bits() - 1)
    }
}

fn in_bounds(x: &[f64], lb: &[f64], ub: &[f64]) -> bool {
    (0..x.len()).all(|i| x[i] >= lb[i] && x[i] <= ub[i])
}

fn step_size_to_bound(x: &[f64], s: &[f64], lb: &[f64], ub: &[f64]) -> (f64, Vec<i32>) {
    let n = x.len();
    let mut steps = vec![f64::INFINITY; n];
    for i in 0..n {
        if s[i] != 0.0 {
            steps[i] = ((lb[i] - x[i]) / s[i]).max((ub[i] - x[i]) / s[i]);
        }
    }
    let min = steps.iter().cloned().fold(f64::INFINITY, f64::min);
    let hits = (0..n).map(|i| if steps[i] == min { if s[i] > 0.0 { 1 } else if s[i] < 0.0 { -1 } else { 0 } } else { 0 }).collect();
    (min, hits)
}

fn intersect_trust_region(x: &[f64], s: &[f64], delta: f64) -> (f64, f64) {
    let a = dot(s, s);
    let b = dot(x, s);
    let c = dot(x, x) - delta * delta;
    let d = (b * b - a * c).sqrt();
    let q = -(b + d.copysign(b));
    let (t1, t2) = (q / a, c / q);
    if t1 < t2 { (t1, t2) } else { (t2, t1) }
}

/// J_h (column-major m x n) times s
fn mat_vec(j: &[f64], m: usize, s: &[f64]) -> Vec<f64> {
    let mut v = vec![0.0; m];
    for (c, &sc) in s.iter().enumerate() {
        if sc != 0.0 {
            for i in 0..m {
                v[i] += j[c * m + i] * sc;
            }
        }
    }
    v
}

fn evaluate_quadratic(j: &[f64], m: usize, g: &[f64], s: &[f64], diag: &[f64]) -> f64 {
    let js = mat_vec(j, m, s);
    let mut q = dot(&js, &js);
    q += (0..s.len()).map(|i| s[i] * diag[i] * s[i]).sum::<f64>();
    0.5 * q + dot(s, g)
}

fn build_quadratic_1d(j: &[f64], m: usize, g: &[f64], s: &[f64], diag: &[f64], s0: Option<&[f64]>) -> (f64, f64, f64) {
    let v = mat_vec(j, m, s);
    let mut a = dot(&v, &v) + (0..s.len()).map(|i| s[i] * diag[i] * s[i]).sum::<f64>();
    a *= 0.5;
    let mut b = dot(g, s);
    let mut c = 0.0;
    if let Some(s0) = s0 {
        let u = mat_vec(j, m, s0);
        b += dot(&u, &v);
        c = 0.5 * dot(&u, &u) + dot(g, s0);
        b += (0..s.len()).map(|i| s0[i] * diag[i] * s[i]).sum::<f64>();
        c += 0.5 * (0..s.len()).map(|i| s0[i] * diag[i] * s0[i]).sum::<f64>();
    }
    (a, b, c)
}

fn minimize_quadratic_1d(a: f64, b: f64, lb: f64, ub: f64, c: f64) -> (f64, f64) {
    let mut t = vec![lb, ub];
    if a != 0.0 {
        let e = -0.5 * b / a;
        if lb < e && e < ub {
            t.push(e);
        }
    }
    let mut best = (t[0], t[0] * (a * t[0] + b) + c);
    for &ti in &t[1..] {
        let y = ti * (a * ti + b) + c;
        if y < best.1 {
            best = (ti, y);
        }
    }
    best
}

/// thin SVD of a column-major (rows x n) matrix, rows >= n: singular values (descending), V
/// (column-major n x n) and U^T f. Householder QR, then one-sided Jacobi on R.
fn svd_uf(a: &[f64], rows: usize, n: usize, f: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut qf = f.to_vec();
    for k in 0..n {
        let col = &a[k * rows + k..(k + 1) * rows];
        let alpha = norm(col);
        if alpha == 0.0 {
            continue;
        }
        let alpha = if col[0] > 0.0 { -alpha } else { alpha };
        let mut v: Vec<f64> = col.to_vec();
        v[0] -= alpha;
        let vn = dot(&v, &v);
        if vn == 0.0 {
            continue;
        }
        for c in k..n {
            let cc = &mut a[c * rows + k..(c + 1) * rows];
            let t = 2.0 * dot(&v, cc) / vn;
            for i in 0..v.len() {
                cc[i] -= t * v[i];
            }
        }
        let t = 2.0 * dot(&v, &qf[k..]) / vn;
        for i in 0..v.len() {
            qf[k + i] -= t * v[i];
        }
    }
    // R (n x n, column-major) into W; one-sided Jacobi: W V = U S
    let mut w = vec![0.0; n * n];
    for c in 0..n {
        for r in 0..=c {
            w[c * n + r] = a[c * rows + r];
        }
    }
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..60 {
        let mut off = 0.0f64;
        for p in 0..n {
            for q in p + 1..n {
                let (wp, wq) = (&w[p * n..(p + 1) * n], &w[q * n..(q + 1) * n]);
                let alpha = dot(wp, wp);
                let beta = dot(wq, wq);
                let gamma = dot(wp, wq);
                if gamma == 0.0 {
                    continue;
                }
                off = off.max(gamma.abs() / (alpha * beta).sqrt());
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for i in 0..n {
                    let (x, y) = (w[p * n + i], w[q * n + i]);
                    w[p * n + i] = c * x - s * y;
                    w[q * n + i] = s * x + c * y;
                    let (x, y) = (v[p * n + i], v[q * n + i]);
                    v[p * n + i] = c * x - s * y;
                    v[q * n + i] = s * x + c * y;
                }
            }
        }
        if off < 1e-15 {
            break;
        }
    }
    let mut sv: Vec<(f64, usize)> = (0..n).map(|c| (norm(&w[c * n..(c + 1) * n]), c)).collect();
    sv.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut s = Vec::with_capacity(n);
    let mut vo = vec![0.0; n * n];
    let mut uf = Vec::with_capacity(n);
    for (o, &(sig, c)) in sv.iter().enumerate() {
        s.push(sig);
        vo[o * n..(o + 1) * n].copy_from_slice(&v[c * n..(c + 1) * n]);
        // U column = W column / sigma; U^T f = W^T (Q^T f)[:n] / sigma
        let u = if sig > 0.0 { dot(&w[c * n..(c + 1) * n], &qf[..n]) / sig } else { 0.0 };
        uf.push(u);
    }
    (s, vo, uf)
}

fn solve_lsq_trust_region(n: usize, m: usize, uf: &[f64], s: &[f64], v: &[f64], delta: f64, initial_alpha: f64) -> (Vec<f64>, f64) {
    let vdot = |y: &[f64]| -> Vec<f64> { (0..n).map(|r| (0..n).map(|c| v[c * n + r] * y[c]).sum()).collect() };
    let phi_d = |alpha: f64, suf: &[f64]| -> (f64, f64) {
        let pn = norm(&(0..n).map(|i| suf[i] / (s[i] * s[i] + alpha)).collect::<Vec<_>>());
        let phi = pn - delta;
        let pp = -(0..n).map(|i| suf[i] * suf[i] / (s[i] * s[i] + alpha).powi(3)).sum::<f64>() / pn;
        (phi, pp)
    };
    let suf: Vec<f64> = (0..n).map(|i| s[i] * uf[i]).collect();
    let full_rank = m >= n && s[n - 1] > EPS * m as f64 * s[0];
    if full_rank {
        let p: Vec<f64> = vdot(&(0..n).map(|i| uf[i] / s[i]).collect::<Vec<_>>()).iter().map(|x| -x).collect();
        if norm(&p) <= delta {
            return (p, 0.0);
        }
    }
    let mut alpha_upper = norm(&suf) / delta;
    let mut alpha_lower = if full_rank {
        let (phi, pp) = phi_d(0.0, &suf);
        -phi / pp
    } else {
        0.0
    };
    let mut alpha = if !full_rank && initial_alpha == 0.0 {
        (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt())
    } else {
        initial_alpha
    };
    for _ in 0..10 {
        if alpha < alpha_lower || alpha > alpha_upper {
            alpha = (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt());
        }
        let (phi, pp) = phi_d(alpha, &suf);
        if phi < 0.0 {
            alpha_upper = alpha;
        }
        let ratio = phi / pp;
        alpha_lower = alpha_lower.max(alpha - ratio);
        alpha -= (phi + delta) * ratio / delta;
        if phi.abs() < 0.01 * delta {
            break;
        }
    }
    let mut p: Vec<f64> = vdot(&(0..n).map(|i| suf[i] / (s[i] * s[i] + alpha)).collect::<Vec<_>>()).iter().map(|x| -x).collect();
    let k = delta / norm(&p);
    for x in p.iter_mut() {
        *x *= k;
    }
    (p, alpha)
}

#[allow(clippy::too_many_arguments)]
fn select_step(x: &[f64], jh: &[f64], m: usize, diag_h: &[f64], g_h: &[f64], mut p: Vec<f64>, mut p_h: Vec<f64>, d: &[f64],
               delta: f64, lb: &[f64], ub: &[f64], theta: f64) -> (Vec<f64>, Vec<f64>, f64) {
    let n = x.len();
    let xp: Vec<f64> = (0..n).map(|i| x[i] + p[i]).collect();
    if in_bounds(&xp, lb, ub) {
        let pv = evaluate_quadratic(jh, m, g_h, &p_h, diag_h);
        return (p, p_h, -pv);
    }
    let (p_stride, hits) = step_size_to_bound(x, &p, lb, ub);
    let mut r_h = p_h.clone();
    for i in 0..n {
        if hits[i] != 0 {
            r_h[i] *= -1.0;
        }
    }
    let mut r: Vec<f64> = (0..n).map(|i| d[i] * r_h[i]).collect();
    for i in 0..n {
        p[i] *= p_stride;
        p_h[i] *= p_stride;
    }
    let x_on: Vec<f64> = (0..n).map(|i| x[i] + p[i]).collect();
    let (_, to_tr) = intersect_trust_region(&p_h, &r_h, delta);
    let (to_bound, _) = step_size_to_bound(&x_on, &r, lb, ub);
    let r_stride = to_bound.min(to_tr);
    let (r_lo, r_up) = if r_stride > 0.0 {
        ((1.0 - theta) * p_stride / r_stride, if r_stride == to_bound { theta * to_bound } else { to_tr })
    } else {
        (0.0, -1.0)
    };
    let r_value;
    if r_lo <= r_up {
        let (a, b, c) = build_quadratic_1d(jh, m, g_h, &r_h, diag_h, Some(&p_h));
        let (rs, rv) = minimize_quadratic_1d(a, b, r_lo, r_up, c);
        r_value = rv;
        for i in 0..n {
            r_h[i] = r_h[i] * rs + p_h[i];
            r[i] = r_h[i] * d[i];
        }
    } else {
        r_value = f64::INFINITY;
    }
    for i in 0..n {
        p[i] *= theta;
        p_h[i] *= theta;
    }
    let p_value = evaluate_quadratic(jh, m, g_h, &p_h, diag_h);
    let mut ag_h: Vec<f64> = g_h.iter().map(|v| -v).collect();
    let mut ag: Vec<f64> = (0..n).map(|i| d[i] * ag_h[i]).collect();
    let to_tr = delta / norm(&ag_h);
    let (to_bound, _) = step_size_to_bound(x, &ag, lb, ub);
    let ag_stride = if to_bound < to_tr { theta * to_bound } else { to_tr };
    let (a, b, _) = build_quadratic_1d(jh, m, g_h, &ag_h, diag_h, None);
    let (ag_stride, ag_value) = minimize_quadratic_1d(a, b, 0.0, ag_stride, 0.0);
    for i in 0..n {
        ag_h[i] *= ag_stride;
        ag[i] *= ag_stride;
    }
    if p_value < r_value && p_value < ag_value {
        (p, p_h, -p_value)
    } else if r_value < p_value && r_value < ag_value {
        (r, r_h, -r_value)
    } else {
        (ag, ag_h, -ag_value)
    }
}

/// least_squares(fun, x0, jac, bounds=(lb, ub), loss, f_scale, x_scale, max_nfev), ftol = xtol = gtol = 1e-8
#[allow(clippy::too_many_arguments)]
pub fn least_squares(pr: &mut impl Problem, x0: &[f64], lb: &[f64], ub: &[f64], x_scale: &[f64], loss: Loss, f_scale: f64,
                     max_nfev: Option<usize>) -> Solution {
    let (ftol, xtol, gtol) = (1e-8, 1e-8, 1e-8);
    let n = x0.len();
    let mut x = make_strictly_feasible(x0, lb, ub, 1e-10);
    let mut f = pr.fun(&x);
    let m = f.len();
    let mut j = pr.jac(&x, &f);
    let mut f_true = f.clone();
    let mut nfev = 1usize;
    let max_nfev = max_nfev.unwrap_or(100 * n);
    let rho = loss_rho(loss, &f, f_scale);
    let mut cost = 0.5 * rho[0].iter().sum::<f64>();
    scale_for_loss(&mut j, m, n, &mut f, &rho);
    let mut g = grad(&j, m, n, &f);
    let scale = x_scale.to_vec();
    let scale_inv: Vec<f64> = scale.iter().map(|s| 1.0 / s).collect();
    let (mut v, dv) = cl_scaling(&x, &g, lb, ub);
    for i in 0..n {
        if dv[i] != 0.0 {
            v[i] *= scale_inv[i];
        }
    }
    let mut delta = norm(&(0..n).map(|i| x[i] * scale_inv[i] / v[i].sqrt()).collect::<Vec<_>>());
    if delta == 0.0 {
        delta = 1.0;
    }
    let mut alpha = 0.0;
    let mut status: Option<i32> = None;
    let mut ja = vec![0.0; (m + n) * n];
    let mut fa = vec![0.0; m + n];
    loop {
        let (mut v, dv) = cl_scaling(&x, &g, lb, ub);
        let g_norm = (0..n).map(|i| (g[i] * v[i]).abs()).fold(0.0, f64::max);
        if g_norm < gtol {
            status = Some(1);
        }
        if status.is_some() || nfev == max_nfev {
            break;
        }
        for i in 0..n {
            if dv[i] != 0.0 {
                v[i] *= scale_inv[i];
            }
        }
        let d: Vec<f64> = (0..n).map(|i| v[i].sqrt() * scale[i]).collect();
        let diag_h: Vec<f64> = (0..n).map(|i| g[i] * dv[i] * scale[i]).collect();
        let g_h: Vec<f64> = (0..n).map(|i| d[i] * g[i]).collect();
        fa[..m].copy_from_slice(&f);
        for c in 0..n {
            for i in 0..m {
                ja[c * (m + n) + i] = j[c * m + i] * d[c];
            }
            for i in 0..n {
                ja[c * (m + n) + m + i] = if i == c { diag_h[c].sqrt() } else { 0.0 };
            }
        }
        let jh: Vec<f64> = (0..n).flat_map(|c| ja[c * (m + n)..c * (m + n) + m].to_vec()).collect();
        let (s, vv, uf) = svd_uf(&ja, m + n, n, &fa);
        let theta = 0.995f64.max(1.0 - g_norm);
        let mut actual_reduction = -1.0;
        let mut x_new = x.clone();
        let mut f_new = f.clone();
        let mut cost_new = cost;
        while actual_reduction <= 0.0 && nfev < max_nfev {
            let (p_h, a2) = solve_lsq_trust_region(n, m, &uf, &s, &vv, delta, alpha);
            alpha = a2;
            let p: Vec<f64> = (0..n).map(|i| d[i] * p_h[i]).collect();
            let (step, step_h, predicted) = select_step(&x, &jh, m, &diag_h, &g_h, p, p_h, &d, delta, lb, ub, theta);
            x_new = make_strictly_feasible(&(0..n).map(|i| x[i] + step[i]).collect::<Vec<_>>(), lb, ub, 0.0);
            f_new = pr.fun(&x_new);
            nfev += 1;
            let step_h_norm = norm(&step_h);
            if !f_new.iter().all(|v| v.is_finite()) {
                delta = 0.25 * step_h_norm;
                continue;
            }
            cost_new = loss_cost(loss, &f_new, f_scale);
            actual_reduction = cost - cost_new;
            let ratio = if predicted > 0.0 {
                actual_reduction / predicted
            } else if predicted == 0.0 && actual_reduction == 0.0 {
                1.0
            } else {
                0.0
            };
            let mut delta_new = delta;
            if ratio < 0.25 {
                delta_new = 0.25 * step_h_norm;
            } else if ratio > 0.75 && step_h_norm > 0.95 * delta {
                delta_new *= 2.0;
            }
            let step_norm = norm(&step);
            let ftol_ok = actual_reduction < ftol * cost && ratio > 0.25;
            let xtol_ok = step_norm < xtol * (xtol + norm(&x));
            status = if ftol_ok && xtol_ok { Some(4) } else if ftol_ok { Some(2) } else if xtol_ok { Some(3) } else { None };
            if status.is_some() {
                break;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
        }
        if actual_reduction > 0.0 {
            x = x_new.clone();
            f = f_new.clone();
            f_true = f.clone();
            cost = cost_new;
            j = pr.jac(&x, &f);
            let rho = loss_rho(loss, &f, f_scale);
            scale_for_loss(&mut j, m, n, &mut f, &rho);
            g = grad(&j, m, n, &f);
        }
    }
    Solution { x, cost, fun: f_true, jac: j, m, nfev, status: status.unwrap_or(0) }
}
