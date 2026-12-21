//! Minimal complex arithmetic + iterative radix-2 FFT (zero crates).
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

/// In-place 1-D FFT. `inverse=false`: forward. Power-of-2 lengths use
/// the iterative radix-2 kernel; other composite lengths (SENSE padding
/// to R*2^k) use recursive Cooley-Tukey with naive prime-factor DFTs.
pub fn fft1d(a: &mut [C], inverse: bool) {
    let n = a.len();
    if !n.is_power_of_two() {
        let out = fft_mixed(a, inverse);
        a.copy_from_slice(&out);
        return;
    }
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
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        let ang = sign * 2.0 * PI / len as f64;
        let wlen = C::new(ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let mut w = C::new(1.0, 0.0);
            for k in 0..len / 2 {
                let u = a[i + k];
                let v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                w = w * wlen;
            }
        }
        len <<= 1;
    }
    if inverse {
        let s = 1.0 / n as f64;
        for v in a.iter_mut() {
            *v = *v * s;
        }
    }
}

/// 2-D FFT on an n x n row-major buffer (rows then columns).
pub fn fft2(a: &mut [C], n: usize, inverse: bool) {
    let mut row = vec![C::default(); n];
    for y in 0..n {
        row.copy_from_slice(&a[y * n..(y + 1) * n]);
        fft1d(&mut row, inverse);
        a[y * n..(y + 1) * n].copy_from_slice(&row);
    }
    let mut col = vec![C::default(); n];
    for x in 0..n {
        for y in 0..n {
            col[y] = a[y * n + x];
        }
        fft1d(&mut col, inverse);
        for y in 0..n {
            a[y * n + x] = col[y];
        }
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

fn fft_mixed(a: &[C], inverse: bool) -> Vec<C> {
    let n = a.len();
    if n == 1 {
        return a.to_vec();
    }
    let p = smallest_prime_factor(n);
    let m = n / p;
    // decimate into p subsequences, transform each
    let mut subs: Vec<Vec<C>> = Vec::with_capacity(p);
    for r in 0..p {
        let sub: Vec<C> = (0..m).map(|i| a[i * p + r]).collect();
        subs.push(fft_mixed(&sub, inverse));
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut out = vec![C::default(); n];
    for k in 0..n {
        let mut sum = C::default();
        for r in 0..p {
            let ang = sign * 2.0 * PI * (r * k) as f64 / n as f64;
            sum = sum + subs[r][k % m] * C::new(ang.cos(), ang.sin());
        }
        out[k] = sum;
    }
    if inverse {
        // scaling applied once at the top call: subcalls already scaled
        // by their own 1/m... correct by multiplying by m/n = 1/p here
        // only when this is a subcall the same rule composes to 1/n.
        for v in out.iter_mut() {
            *v = *v * (1.0 / p as f64);
        }
    }
    out
}
