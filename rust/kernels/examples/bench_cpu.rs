//! How fast this machine does plain f64 arithmetic right now (sanity check for the other timings).
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let n = 50_000_000usize;
    let v: Vec<f64> = (0..4096).map(|i| 1.0 + i as f64 * 1e-3).collect();
    let t = Instant::now();
    let mut acc = [0.0f64; 8];
    for i in 0..n / 8 {
        for j in 0..8 {
            acc[j] += v[(i * 8 + j) & 4095] * 1.000001;
        }
    }
    let e = t.elapsed().as_secs_f64();
    println!("mul-add: {:.2} ns/op ({})", e / n as f64 * 1e9, black_box(acc.iter().sum::<f64>()));
    let t = Instant::now();
    let mut acc = [0.0f64; 8];
    for i in 0..n / 8 {
        for j in 0..8 {
            acc[j] += 1.0 / v[(i * 8 + j) & 4095];
        }
    }
    let e = t.elapsed().as_secs_f64();
    println!("div: {:.2} ns/op ({})", e / n as f64 * 1e9, black_box(acc.iter().sum::<f64>()));
    let t = Instant::now();
    let mut acc = 0.0f64;
    for i in 0..n / 8 {
        acc += black_box(v[i & 4095]).atan();
    }
    let e = t.elapsed().as_secs_f64();
    println!("libm atan: {:.2} ns/op ({})", e / (n / 8) as f64 * 1e9, black_box(acc));
}
