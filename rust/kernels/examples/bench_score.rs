//! Timing of the grid score alone, without Python: rust/cargo.sh run --release --example bench_score
use shot2fov_kernels::fit::{Lines, axes};
use std::time::Instant;

fn main() {
    let mut seed = 12345u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for n in [8usize, 100, 1000] {
        let mut l = Lines { mx: vec![], my: vec![], ux: vec![], uy: vec![], w: vec![], sd: vec![] };
        for _ in 0..n {
            l.mx.push(rnd() * 1000.0 - 500.0);
            l.my.push(rnd() * 600.0 - 300.0);
            let a = rnd() * 6.28;
            l.ux.push(a.cos());
            l.uy.push(a.sin());
            l.w.push(1.0 / n as f64);
            l.sd.push(0.01);
        }
        let grid: Vec<_> = (0..2556).map(|_| axes(rnd() * 1.5, rnd() * 3.0 - 1.5)).collect();
        for fast in [false, true] {
            let mut best = f64::INFINITY;
            let mut s = 0.0;
            for _ in 0..5 {
                let t = Instant::now();
                for a in &grid {
                    s += if fast { l.score_fast(a, 800.0, 0.02) } else { l.score_one(a, 800.0, 0.02) };
                }
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!("n {n:5} fast {fast:5}: {:.2} ms, {:.1} ns/term ({s:.3})", best * 1e3, best / (n as f64 * 2556.0) * 1e9);
        }
    }
}
