//! Minimal complex arithmetic + radix-2 / mixed-radix FFT (zero crates).
//! Conventions: forward FFT uses exp(-2*pi*i*k*n/N), inverse exp(+...)/N.
//! Images are stored row-major [y][x]; k-space buffers are fftshifted so
//! DC sits at (n/2, n/2) for display and for line-acquisition masking.

use std::f64::consts::PI;

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct C {
    pub re: f64,
    pub im: f64,
}

impl C {
    pub fn new(re: f64, im: f64) -> Self {
        C { re, im }
    }
    pub fn polar(mag: f64, phase: f64) -> Self {
        C::new(mag * phase.cos(), mag * phase.sin())
    }
    pub fn abs(&self) -> f64 {
        (self.re * self.re + self.im * self.im).sqrt()
    }
    pub fn arg(&self) -> f64 {
        self.im.atan2(self.re)
    }
    pub fn conj(&self) -> Self {
        C::new(self.re, -self.im)
    }
}

impl std::ops::Add for C {
    type Output = C;
    fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
}
impl std::ops::Sub for C {
    type Output = C;
    fn sub(self, o: C) -> C {
        C::new(self.re - o.re, self.im - o.im)
    }
}
impl std::ops::Mul for C {
    type Output = C;
    fn mul(self, o: C) -> C {
        C::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
}
impl std::ops::Mul<f64> for C {
    type Output = C;
    fn mul(self, s: f64) -> C {
        C::new(self.re * s, self.im * s)
    }
}

/// Precomputed twiddles exp(-+2 pi i k / n) for one transform length.
/// Direct evaluation (rather than a running product) keeps round-off at
/// the 1e-16 level and lets a 2-D transform share one table.
struct Plan {
    n: usize,
    tw: Vec<C>,
    inverse: bool,
}

impl Plan {
    fn new(n: usize, inverse: bool) -> Self {
        let sign = if inverse { 2.0 } else { -2.0 };
        let tw = (0..n)
            .map(|k| C::polar(1.0, sign * PI * k as f64 / n as f64))
            .collect();
        Plan { n, tw, inverse }
    }

    fn run(&self, a: &mut [C], scratch: &mut Vec<C>) {
        if self.n.is_power_of_two() {
            self.radix2(a);
        } else {
            scratch.clear();
            scratch.extend_from_slice(a);
            self.mixed(scratch, 0, 1, a);
        }
        if self.inverse {
            let s = 1.0 / self.n as f64;
            for v in a.iter_mut() {
                *v = *v * s;
            }
        }
    }

    fn radix2(&self, a: &mut [C]) {
        let n = self.n;
        // bit-reversal permutation
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                a.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let (half, stride) = (len / 2, n / len);
            for block in a.chunks_exact_mut(len) {
                let (lo, hi) = block.split_at_mut(half);
                for (k, (u, v)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
                    let t = *v * self.tw[k * stride];
                    *v = *u - t;
                    *u = *u + t;
                }
            }
            len <<= 1;
        }
    }

    /// Recursive decimation in time for composite lengths (SENSE padding
    /// to R*2^k). Reads `src[offset + i*stride]`, writes `out` in place.
    fn mixed(&self, src: &[C], offset: usize, stride: usize, out: &mut [C]) {
        let n = out.len();
        if n == 1 {
            out[0] = src[offset];
            return;
        }
        let p = smallest_prime_factor(n);
        let m = n / p;
        for r in 0..p {
            self.mixed(src, offset + r * stride, stride * p, &mut out[r * m..(r + 1) * m]);
        }
        let mut t = vec![C::default(); p];
        for k in 0..m {
            for (r, tr) in t.iter_mut().enumerate() {
                *tr = out[r * m + k] * self.tw[(r * k * stride) % self.n];
            }
            for q in 0..p {
                let mut sum = t[0];
                for (r, &tr) in t.iter().enumerate().skip(1) {
                    sum = sum + tr * self.tw[(r * q * m * stride) % self.n];
                }
                out[q * m + k] = sum;
            }
        }
    }
}

fn smallest_prime_factor(n: usize) -> usize {
    let mut p = 2;
    while p * p <= n {
        if n % p == 0 {
            return p;
        }
        p += 1;
    }
    n
}

/// In-place 1-D FFT of any length. `inverse=false`: forward.
pub fn fft1d(a: &mut [C], inverse: bool) {
    Plan::new(a.len(), inverse).run(a, &mut Vec::new());
}

/// 2-D FFT on an n x n row-major buffer (rows then columns).
pub fn fft2(a: &mut [C], n: usize, inverse: bool) {
    let plan = Plan::new(n, inverse);
    let mut scratch = Vec::new();
    for row in a.chunks_exact_mut(n) {
        plan.run(row, &mut scratch);
    }
    // transpose blocks of columns so the column pass stays in cache
    const B: usize = 8;
    let mut cols = vec![C::default(); n * B];
    let mut x0 = 0;
    while x0 < n {
        let w = B.min(n - x0);
        for y in 0..n {
            for b in 0..w {
                cols[b * n + y] = a[y * n + x0 + b];
            }
        }
        for b in 0..w {
            plan.run(&mut cols[b * n..(b + 1) * n], &mut scratch);
        }
        for y in 0..n {
            for b in 0..w {
                a[y * n + x0 + b] = cols[b * n + y];
            }
        }
        x0 += B;
    }
}

/// fftshift / ifftshift are identical for even n: swap quadrants.
pub fn shift2(a: &mut [C], n: usize) {
    let h = n / 2;
    for y in 0..h {
        for x in 0..n {
            let x2 = (x + h) % n;
            a.swap(y * n + x, (y + h) * n + x2);
        }
    }
}

/// Image -> fftshifted k-space.
pub fn image_to_kspace(img: &[C], n: usize) -> Vec<C> {
    let mut k = img.to_vec();
    fft2(&mut k, n, false);
    shift2(&mut k, n);
    k
}

/// fftshifted k-space -> image (inverse FFT reconstruction).
pub fn kspace_to_image(k: &[C], n: usize) -> Vec<C> {
    let mut img = k.to_vec();
    shift2(&mut img, n);
    fft2(&mut img, n, true);
    img
}
