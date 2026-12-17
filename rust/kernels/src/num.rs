//! numpy's reductions, rounded the way numpy rounds them, so that kernels can give the same bits.

/// numpy's pairwise summation (`a.sum()` of a contiguous float64 or float32 array, and the rows of
/// `a.sum(-1)`): eight running sums over blocks of up to 128, halves above that, starting from 0.
pub trait Float: Copy + std::ops::Add<Output = Self> {
    const ZERO: Self;
}
impl Float for f64 {
    const ZERO: f64 = 0.0;
}
impl Float for f32 {
    const ZERO: f32 = 0.0;
}

pub fn pairwise<T: Float>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        let mut r = T::ZERO;
        for &x in a {
            r = r + x;
        }
        r
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] = r[j] + a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res = res + a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}

/// Pairwise sum of f(i) for i in 0..n without materialising the array (same order as `pairwise`).
#[inline]
pub fn pairwise_map<T: Float>(n: usize, f: &mut impl FnMut(usize) -> T) -> T {
    pairwise_map_from(0, n, f)
}

fn pairwise_map_from<T: Float>(off: usize, n: usize, f: &mut impl FnMut(usize) -> T) -> T {
    if n < 8 {
        let mut r = T::ZERO;
        for i in 0..n {
            r = r + f(off + i);
        }
        r
    } else if n <= 128 {
        let mut r = [f(off), f(off + 1), f(off + 2), f(off + 3), f(off + 4), f(off + 5), f(off + 6), f(off + 7)];
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] = r[j] + f(off + i + j);
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res = res + f(off + i);
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_map_from(off, n2, f) + pairwise_map_from(off + n2, n - n2, f)
    }
}

/// np.median of a slice (copies it).
pub fn median(a: &[f64]) -> f64 {
    let mut v = a.to_vec();
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    if v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let h = n / 2;
    let (_, &mut hi, _) = v.select_nth_unstable_by(h, |a, b| a.partial_cmp(b).unwrap());
    if n % 2 == 1 {
        hi
    } else {
        let lo = v[..h].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        // np.mean of the two: (0 + lo + hi) / 2
        ((0.0 + lo) + hi) / 2.0
    }
}

/// Python's max(a, b) for floats: a unless b > a.
#[inline]
pub fn pymax(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}
