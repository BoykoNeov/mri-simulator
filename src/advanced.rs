//! v0.2 expansions: non-Cartesian trajectories + gridding, SENSE parallel
//! imaging, diffusion tensor, EPI readout effects, Dixon fat-water
//! separation, relaxometry fitting. Same rule as the core: effects are
//! simulated through the acquisition/reconstruction chain, not painted on.

use crate::fft::{self, C};
use crate::{Input, Props, SEQ_DWI};

/// Deterministic RNG (xorshift64*) so noise is reproducible run to run.
pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn gaussian(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ---------------------------------------------------------------- DTI ----

/// Eigenvalues of a cylindrically symmetric diffusion tensor with given
/// mean diffusivity (ADC) and fractional anisotropy.
/// lambda1 = m(1+2a), lambda_perp = m(1-a), FA^2 = 3a^2/(1+2a^2).
pub fn tensor_eigenvalues(mean_adc: f64, fa: f64) -> (f64, f64) {
    let fa = fa.clamp(0.0, 0.99);
    let a = (fa * fa / (3.0 - 2.0 * fa * fa)).sqrt();
    (mean_adc * (1.0 + 2.0 * a), mean_adc * (1.0 - a))
}

/// FA from eigenvalues (standard definition).
pub fn fa_from_eigenvalues(l1: f64, l2: f64, l3: f64) -> f64 {
    let m = (l1 + l2 + l3) / 3.0;
    let num = (l1 - m).powi(2) + (l2 - m).powi(2) + (l3 - m).powi(2);
    let den = l1 * l1 + l2 * l2 + l3 * l3;
    if den <= 0.0 {
        0.0
    } else {
        (1.5 * num / den).sqrt()
    }
}

/// Apparent ADC along a diffusion gradient at angle `grad_deg` to a fibre
/// at `fiber_deg`: g^T D g = lambda_perp + (lambda1-lambda_perp) cos^2.
pub fn directional_adc(mean_adc: f64, fa: f64, grad_deg: f64, fiber_deg: f64) -> f64 {
    let (l1, lp) = tensor_eigenvalues(mean_adc, fa);
    let c = (grad_deg - fiber_deg).to_radians().cos();
    lp + (l1 - lp) * c * c
}

// ------------------------------------------------------- trajectories ----

fn sample_bilinear(k: &[C], n: usize, kx: f64, ky: f64) -> C {
    // k is fftshifted; kx,ky in cycles/FOV, DC at (n/2,n/2)
    let fx = kx + n as f64 / 2.0;
    let fy = ky + n as f64 / 2.0;
    let x0 = fx.floor() as i64;
    let y0 = fy.floor() as i64;
    let dx = fx - x0 as f64;
    let dy = fy - y0 as f64;
    let mut sum = C::default();
    for (ox, wx) in [(0i64, 1.0 - dx), (1, dx)] {
        for (oy, wy) in [(0i64, 1.0 - dy), (1, dy)] {
            let ix = x0 + ox;
            let iy = y0 + oy;
            if ix >= 0 && ix < n as i64 && iy >= 0 && iy < n as i64 {
                sum = sum + k[iy as usize * n + ix as usize] * (wx * wy);
            }
        }
    }
    sum
}

struct Sample {
    kx: f64,
    ky: f64,
    val: C,
    /// density-compensation weight
    w: f64,
}

/// Generate trajectory sample positions (kx, ky, density weight, shot id).
/// Radial: golden-angle spokes (partial acquisition stays uniform).
/// Spiral: Archimedean interleaves.
fn trajectory_points(n: usize, traj: usize, r_und: f64, acq: f64, kkeep: f64) -> (Vec<(f64, f64, f64, usize)>, usize) {
    let kmax = n as f64 / 2.0 * kkeep;
    let mut pts = Vec::new();
    if traj == 1 {
        // Nyquist spokes for radial: pi*n/2; undersample by R
        let spokes_full = (std::f64::consts::PI * n as f64 / 2.0 / r_und).round().max(4.0) as usize;
        let spokes = ((spokes_full as f64 * acq).round() as usize).max(2);
        let golden = 111.246_f64.to_radians();
        for s in 0..spokes {
            let theta = (s as f64 * golden) % std::f64::consts::PI;
            let (sin, cos) = theta.sin_cos();
            let mut kr = -kmax;
            while kr <= kmax {
                // density compensation ~ |kr| (area element in polar k-space)
                let w = kr.abs() / (n as f64 / 2.0) + 0.02;
                pts.push((kr * cos, kr * sin, w, s));
                kr += 1.0;
            }
        }
        (pts, spokes)
    } else {
        // spiral interleaves
        let interleaves_full = (32.0 / r_und).round().max(2.0) as usize;
        let interleaves = ((interleaves_full as f64 * acq).round() as usize).max(1);
        let turns = n as f64 / 10.0;
        let per = n * 6;
        for s in 0..interleaves {
            let offset = 2.0 * std::f64::consts::PI * s as f64 / interleaves_full as f64;
            for i in 0..per {
                let t = i as f64 / per as f64;
                let kr = kmax * t;
                let theta = 2.0 * std::f64::consts::PI * turns * t + offset;
                let w = kr / (n as f64 / 2.0) + 0.02;
                pts.push((kr * theta.cos(), kr * theta.sin(), w, s));
            }
        }
        (pts, interleaves)
    }
}

/// Grid weighted samples onto the Cartesian grid (triangular kernel),
/// inverse FFT, and calibrate scale against a constant-image prescan so
/// mean brightness is preserved exactly.
fn grid_and_recon(samples: &[Sample], n: usize) -> (Vec<C>, Vec<C>) {
    let mut grid = vec![C::default(); n * n];
    for s in samples {
        let fx = s.kx + n as f64 / 2.0;
        let fy = s.ky + n as f64 / 2.0;
        let x0 = fx.floor() as i64;
        let y0 = fy.floor() as i64;
        for ox in -1..=1i64 {
            for oy in -1..=1i64 {
                let ix = x0 + ox;
                let iy = y0 + oy;
                if ix < 0 || ix >= n as i64 || iy < 0 || iy >= n as i64 {
                    continue;
                }
                let wx = (1.0 - (fx - ix as f64).abs()).max(0.0);
                let wy = (1.0 - (fy - iy as f64).abs()).max(0.0);
                if wx * wy > 0.0 {
                    let idx = iy as usize * n + ix as usize;
                    grid[idx] = grid[idx] + s.val * (s.w * wx * wy);
                }
            }
        }
    }
    let recon = fft::kspace_to_image(&grid, n);
    (recon, grid)
}

/// Radial/spiral acquisition + gridding reconstruction.
/// Returns (recon image, gridded k-space for display, shot count).
pub fn trajectory_recon(
    kspace: &[C],
    n: usize,
    inp: &Input,
    sigma_k: f64,
) -> (Vec<C>, Vec<C>, usize) {
    let (pts, shots) = trajectory_points(n, inp.traj, inp.undersample, inp.acq, inp.kkeep);
    let mut rng = Rng(0x51AB_3C9D_77E1_2043);
    let samples: Vec<Sample> = pts
        .iter()
        .map(|&(kx, ky, w, shot)| {
            let mut val = sample_bilinear(kspace, n, kx, ky);
            if inp.motion > 0.0 {
                // per-shot phase error: radial/spiral spread it as streaks /
                // blur rather than coherent ghosts
                let ph = inp.motion * 1.2 * (shot as f64 * 0.7).sin();
                val = val * C::polar(1.0, ph);
            }
            if sigma_k > 0.0 {
                val = val + C::new(rng.gaussian() * sigma_k, rng.gaussian() * sigma_k);
            }
            Sample { kx, ky, val, w }
        })
        .collect();
    let (_, grid) = grid_and_recon(&samples, n);
    // Iterative CG reconstruction on the density-weighted normal
    // equations (A^H W A + lambda I) x = A^H W b, where A = bilinear
    // k-space sampling of FFT(x) and A^H its exact adjoint (bilinear
    // splat + IFFT, up to a global scale that cancels). This replaces
    // the old gridding + prescan calibration, whose DC overweighting
    // (every spoke through k=0) produced a pedestal and crushed
    // contrast while preserving the mean.
    let splat = |vals: &[C]| -> Vec<C> {
        let mut g = vec![C::default(); n * n];
        for (s, &v) in samples.iter().zip(vals) {
            let fx = s.kx + n as f64 / 2.0;
            let fy = s.ky + n as f64 / 2.0;
            let x0 = fx.floor() as i64;
            let y0 = fy.floor() as i64;
            let dx = fx - x0 as f64;
            let dy = fy - y0 as f64;
            for (ox, wx) in [(0i64, 1.0 - dx), (1, dx)] {
                for (oy, wy) in [(0i64, 1.0 - dy), (1, dy)] {
                    let ix = x0 + ox;
                    let iy = y0 + oy;
                    if ix >= 0 && ix < n as i64 && iy >= 0 && iy < n as i64 {
                        let idx = iy as usize * n + ix as usize;
                        g[idx] = g[idx] + v * (wx * wy);
                    }
                }
            }
        }
        g
    };
    let apply_a = |x: &[C]| -> Vec<C> {
        let k = fft::image_to_kspace(x, n);
        samples
            .iter()
            .map(|s| sample_bilinear(&k, n, s.kx, s.ky))
            .collect()
    };
    let apply_ahw = |vals: &[C]| -> Vec<C> {
        let weighted: Vec<C> = samples
            .iter()
            .zip(vals)
            .map(|(s, &v)| v * s.w)
            .collect();
        fft::kspace_to_image(&splat(&weighted), n)
    };
    let b_vals: Vec<C> = samples.iter().map(|s| s.val).collect();
    let rhs = apply_ahw(&b_vals);
    // Tikhonov level relative to the normal-operator scale
    let w_sum: f64 = samples.iter().map(|s| s.w).sum();
    let lambda = 0.001 * w_sum / (n * n) as f64;
    let apply_n = |x: &[C]| -> Vec<C> {
        let ax = apply_a(x);
        let mut y = apply_ahw(&ax);
        for (yi, &xi) in y.iter_mut().zip(x) {
            *yi = *yi + xi * lambda;
        }
        y
    };
    let dot = |a: &[C], b: &[C]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(u, v)| (u.conj() * *v).re)
            .sum()
    };
    let mut x = vec![C::default(); n * n];
    let mut r = rhs.clone();
    let mut p_dir = r.clone();
    let mut rs = dot(&r, &r);
    let rs0 = rs.max(1e-30);
    // iteration cap by matrix size (RMSE floor is model-limited, not
    // iteration-limited; keeps 256 interactive)
    let cg_iters = match n {
        256 => 20,
        128 => 40,
        _ => 60,
    };
    for _ in 0..cg_iters {
        if rs / rs0 < 1e-10 {
            break;
        }
        let ap = apply_n(&p_dir);
        let pap = dot(&p_dir, &ap);
        if pap.abs() < 1e-30 {
            break;
        }
        let alpha = rs / pap;
        for i in 0..n * n {
            x[i] = x[i] + p_dir[i] * alpha;
            r[i] = r[i] - ap[i] * alpha;
        }
        let rs_new = dot(&r, &r);
        let beta = rs_new / rs;
        for i in 0..n * n {
            p_dir[i] = r[i] + p_dir[i] * beta;
        }
        rs = rs_new;
    }
    let recon = x;
    (recon, grid, shots)
}

// ------------------------------------------------------------- SENSE -----

/// Coil sensitivity maps: 8 coils around the object, smooth magnitude
/// falloff + phase variation, normalised so sum |sens|^2 = 1 per voxel.
pub fn coil_sensitivities(n: usize) -> Vec<Vec<C>> {
    coil_sensitivities_scaled(n, 1.0)
}

fn coil_sensitivities_scaled(n: usize, scale: f64) -> Vec<Vec<C>> {
    let coils = 8;
    let mut sens = vec![vec![C::default(); n * n]; coils];
    for iy in 0..n {
        for ix in 0..n {
            let x = (ix as f64 / n as f64 * 2.0 - 1.0) * scale;
            let y = (iy as f64 / n as f64 * 2.0 - 1.0) * scale;
            let mut norm = 0.0;
            for c in 0..coils {
                let ang = 2.0 * std::f64::consts::PI * c as f64 / coils as f64;
                let (cx, cy) = (1.15 * ang.cos(), 1.15 * ang.sin());
                let d2 = (x - cx).powi(2) + (y - cy).powi(2);
                let mag = 1.0 / (0.30 + d2);
                let phase = 2.2 * (x * ang.cos() + y * ang.sin());
                let v = C::polar(mag, phase);
                sens[c][iy * n + ix] = v;
                norm += v.abs().powi(2);
            }
            let inv = 1.0 / norm.sqrt().max(1e-12);
            for c in 0..coils {
                sens[c][iy * n + ix] = sens[c][iy * n + ix] * inv;
            }
        }
    }
    sens
}

/// Invert a small complex matrix (Gauss-Jordan with partial pivoting).
fn invert_complex(a: &[Vec<C>]) -> Vec<Vec<C>> {
    let m = a.len();
    let mut aug: Vec<Vec<C>> = (0..m)
        .map(|i| {
            let mut row = a[i].clone();
            for j in 0..m {
                row.push(if i == j { C::new(1.0, 0.0) } else { C::default() });
            }
            row
        })
        .collect();
    for col in 0..m {
        // pivot
        let mut piv = col;
        let mut best = aug[col][col].abs();
        for r in col + 1..m {
            if aug[r][col].abs() > best {
                best = aug[r][col].abs();
                piv = r;
            }
        }
        aug.swap(col, piv);
        let d = aug[col][col];
        let inv_d = C::new(d.re, -d.im) * (1.0 / (d.abs().powi(2)).max(1e-18));
        for j in 0..2 * m {
            aug[col][j] = aug[col][j] * inv_d;
        }
        for r in 0..m {
            if r != col {
                let f = aug[r][col];
                if f.abs() > 0.0 {
                    for j in 0..2 * m {
                        let sub = aug[col][j] * f;
                        aug[r][j] = aug[r][j] - sub;
                    }
                }
            }
        }
    }
    aug.iter().map(|row| row[m..].to_vec()).collect()
}

/// SENSE reconstruction: simulate 8-coil acquisition with R-fold line
/// undersampling (plus motion/noise per coil), then unfold aliased pixel
/// groups by least squares. Returns (recon, coil-0 acquired k-space,
/// mean g-factor over non-air voxels).
pub fn sense_recon(
    clean_image: &[C],
    tissue_map: &[f64],
    n: usize,
    inp: &Input,
    sigma_k: f64,
) -> (Vec<C>, Vec<C>, f64) {
    let r = (inp.undersample.round() as usize).clamp(2, 4);
    // Pad to R*2^k >= n so fold-over groups are exact and the mixed-radix
    // FFT stays fast (R=3 on a 128 matrix pads to 192). Object centred.
    let mut n2 = r;
    while n2 < n {
        n2 *= 2;
    }
    let off = (n2 - n) / 2;
    let mut padded = vec![C::default(); n2 * n2];
    for iy in 0..n {
        for ix in 0..n {
            padded[(iy + off) * n2 + ix + off] = clean_image[iy * n + ix];
        }
    }
    let sens = coil_sensitivities_scaled(n2, n2 as f64 / n as f64);
    let coils = sens.len();
    let mut aliased: Vec<Vec<C>> = Vec::with_capacity(coils);
    let mut coil0_k_full = vec![C::default(); n2 * n2];
    for c in 0..coils {
        let coil_img: Vec<C> = (0..n2 * n2).map(|i| padded[i] * sens[c][i]).collect();
        let mut k = fft::image_to_kspace(&coil_img, n2);
        let mut rng = Rng(0xB529_7A4D_3F21_9C85 ^ (c as u64).wrapping_mul(0x9E37_79B9));
        for iy in 0..n2 {
            let ky = iy as i64 - n2 as i64 / 2;
            let keep = ky.rem_euclid(r as i64) == 0
                && (ky as f64) >= -(inp.partial_fourier * n2 as f64 / 2.0);
            let mphase = if inp.motion > 0.0 {
                inp.motion * 1.4 * (2.0 * std::f64::consts::PI * 3.0 * iy as f64 / n2 as f64 + 1.0).sin()
            } else {
                0.0
            };
            for ix in 0..n2 {
                let idx = iy * n2 + ix;
                if keep {
                    k[idx] = k[idx] * C::polar(1.0, mphase);
                    if sigma_k > 0.0 {
                        k[idx] = k[idx]
                            + C::new(rng.gaussian() * sigma_k, rng.gaussian() * sigma_k);
                    }
                } else {
                    k[idx] = C::default();
                }
            }
        }
        if c == 0 {
            coil0_k_full = k.clone();
        }
        let mut img = fft::kspace_to_image(&k, n2);
        for v in img.iter_mut() {
            *v = *v * r as f64;
        }
        aliased.push(img);
    }
    // unfold on padded grid, then crop
    let mut recon2 = vec![C::default(); n2 * n2];
    let (mut g_sum, mut g_count) = (0.0, 0usize);
    let step = n2 / r;
    for y0 in 0..step {
        for x in 0..n2 {
            let mut s_mat: Vec<Vec<C>> = vec![vec![C::default(); r]; coils];
            let mut a_vec: Vec<C> = vec![C::default(); coils];
            for c in 0..coils {
                a_vec[c] = aliased[c][y0 * n2 + x];
                for k in 0..r {
                    s_mat[c][k] = sens[c][(y0 + k * step) * n2 + x];
                }
            }
            let mut m_mat = vec![vec![C::default(); r]; r];
            let mut b_vec = vec![C::default(); r];
            for i in 0..r {
                for j in 0..r {
                    let mut sum = C::default();
                    for c in 0..coils {
                        sum = sum + s_mat[c][i].conj() * s_mat[c][j];
                    }
                    m_mat[i][j] = sum;
                }
                m_mat[i][i] = m_mat[i][i] + C::new(1e-5, 0.0);
                let mut sum = C::default();
                for c in 0..coils {
                    sum = sum + s_mat[c][i].conj() * a_vec[c];
                }
                b_vec[i] = sum;
            }
            let m_inv = invert_complex(&m_mat);
            for k in 0..r {
                let mut val = C::default();
                for j in 0..r {
                    val = val + m_inv[k][j] * b_vec[j];
                }
                let idx2 = (y0 + k * step) * n2 + x;
                recon2[idx2] = val;
                // g-factor over object voxels only
                let oy = (y0 + k * step) as i64 - off as i64;
                let ox = x as i64 - off as i64;
                if oy >= 0 && oy < n as i64 && ox >= 0 && ox < n as i64
                    && tissue_map[oy as usize * n + ox as usize] > 0.5
                {
                    let g = (m_inv[k][k].re.max(0.0) * m_mat[k][k].re.max(0.0)).sqrt();
                    g_sum += g;
                    g_count += 1;
                }
            }
        }
    }
    let mut recon = vec![C::default(); n * n];
    for iy in 0..n {
        for ix in 0..n {
            recon[iy * n + ix] = recon2[(iy + off) * n2 + ix + off];
        }
    }
    // coil-0 k-space cropped/padded back to n x n for display
    let mut coil0_k = vec![C::default(); n * n];
    for iy in 0..n {
        for ix in 0..n {
            let sy = iy + off;
            let sx = ix + off;
            if sy < n2 && sx < n2 {
                coil0_k[iy * n + ix] = coil0_k_full[sy * n2 + sx];
            }
        }
    }
    let g_mean = if g_count > 0 { g_sum / g_count as f64 } else { 1.0 };
    (recon, coil0_k, g_mean)
}

// -------------------------------------------------------------- Dixon ----

/// Two-point Dixon: synthesise in-phase / opposed-phase echoes from the
/// true water/fat images with B0 phase accrual, then separate using an
/// estimated field map (shim-only, no metal dipole). Where the estimate
/// is wrong (near metal, strong shim error) water/fat swap or leak.
/// Returns (water_est, fat_est, error_pct vs true water).
pub fn dixon_separate(
    water: &[C],
    fat: &[C],
    df_hz: &[f64],
    df_est_hz: &[f64],
    chem_hz: f64,
) -> (Vec<C>, Vec<C>, f64) {
    let period_s = 1.0 / chem_hz; // fat-water period
    let t1 = 2.0 * period_s; // in-phase echo
    let t2 = t1 + period_s / 2.0; // opposed-phase echo
    let n = water.len();
    let mut w_est = vec![C::default(); n];
    let mut f_est = vec![C::default(); n];
    let (mut err_e, mut true_e) = (0.0, 0.0);
    for i in 0..n {
        let s1 = (water[i] + fat[i] * C::polar(1.0, -2.0 * std::f64::consts::PI * chem_hz * t1))
            * C::polar(1.0, 2.0 * std::f64::consts::PI * df_hz[i] * t1);
        let s2 = (water[i] + fat[i] * C::polar(1.0, -2.0 * std::f64::consts::PI * chem_hz * t2))
            * C::polar(1.0, 2.0 * std::f64::consts::PI * df_hz[i] * t2);
        let a = s1 * C::polar(1.0, -2.0 * std::f64::consts::PI * df_est_hz[i] * t1);
        let b = s2 * C::polar(1.0, -2.0 * std::f64::consts::PI * df_est_hz[i] * t2);
        w_est[i] = (a + b) * 0.5;
        f_est[i] = (a - b) * 0.5;
        // magnitude error: a global phase rotation of the estimate is
        // clinically irrelevant, leakage/swap is not
        err_e += (w_est[i].abs() - water[i].abs()).powi(2);
        true_e += water[i].abs().powi(2);
    }
    let err_pct = if true_e > 0.0 {
        100.0 * (err_e / true_e).sqrt()
    } else {
        0.0
    };
    (w_est, f_est, err_pct)
}

// ---------------------------------------------------------------- EPI ----

/// EPI geometric distortion: off-resonance shifts signal along the
/// phase-encode direction by df * T_acq pixels (PE bandwidth per pixel
/// is 1/T_acq). Bilinear warp with wrap.
pub fn epi_warp(img: &[C], n: usize, df_hz: &[f64], esp_ms: f64) -> Vec<C> {
    let t_acq_s = n as f64 * esp_ms / 1000.0;
    let mut out = vec![C::default(); n * n];
    for iy in 0..n {
        for ix in 0..n {
            let idx = iy * n + ix;
            let dy = df_hz[idx] * t_acq_s; // pixels
            let src_y = iy as f64 - dy;
            let y0 = src_y.floor();
            let frac = src_y - y0;
            let ya = (y0 as i64).rem_euclid(n as i64) as usize;
            let yb = (y0 as i64 + 1).rem_euclid(n as i64) as usize;
            out[idx] = img[ya * n + ix] * (1.0 - frac) + img[yb * n + ix] * frac;
        }
    }
    out
}

/// Nyquist ghost amplitude ratio for alternating-line phase error phi:
/// replica/original = tan(phi/2).
pub fn epi_ghost_ratio(phi_rad: f64) -> f64 {
    (phi_rad / 2.0).tan()
}

// ------------------------------------------------------ relaxometry ------

/// Simulate a mapping acquisition for the probe tissue and fit it.
/// map_mode: 1 = multi-echo T2, 2 = inversion-recovery T1, 3 = multi-b ADC.
/// Returns (fitted, true, err_pct, points[(x, measured, fitted)] x16).
pub fn fit_relaxometry(
    inp: &Input,
    p: &Props,
    sigma: f64,
) -> (f64, f64, f64, Vec<(f64, f64, f64)>) {
    let mut rng = Rng(0x3D7A_91C4_5E08_B6F2);
    let (xs, true_val, model): (Vec<f64>, f64, Box<dyn Fn(f64, f64) -> f64>) = match inp.map_mode {
        2 => {
            // IR T1 mapping, TR long
            let tr = 8000.0;
            let xs: Vec<f64> = (0..16)
                .map(|i| 50.0 * (80.0f64).powf(i as f64 / 15.0))
                .collect();
            let te_factor = (-inp.te_ms.min(30.0) / p.t2).exp();
            (
                xs,
                p.t1,
                Box::new(move |ti: f64, t1: f64| {
                    (1.0 - 2.0 * (-ti / t1).exp() + (-tr / t1).exp()).abs() * te_factor
                }),
            )
        }
        3 => {
            let xs: Vec<f64> = (0..16).map(|i| i as f64 * 2000.0 / 15.0).collect();
            (
                xs,
                p.adc,
                Box::new(|b: f64, adc: f64| (-b * adc / 1000.0).exp()),
            )
        }
        _ => {
            // multi-echo spin-echo T2 mapping
            let xs: Vec<f64> = (0..16).map(|i| 10.0 + i as f64 * 190.0 / 15.0).collect();
            let tr_factor = 1.0 - (-inp.tr_ms.max(2000.0) / p.t1).exp();
            (
                xs,
                p.t2,
                Box::new(move |te: f64, t2: f64| tr_factor * (-te / t2).exp()),
            )
        }
    };
    let amp_true = p.pd.max(0.05);
    let measured: Vec<f64> = xs
        .iter()
        .map(|&x| {
            let clean = amp_true * model(x, true_val);
            if sigma > 0.0 {
                (clean + rng.gaussian() * sigma).max(0.0)
            } else {
                clean
            }
        })
        .collect();
    // grid + refine over log-parameter, linear amplitude solved exactly
    let fit_for = |param: f64| -> (f64, f64) {
        let basis: Vec<f64> = xs.iter().map(|&x| model(x, param)).collect();
        let num: f64 = basis.iter().zip(&measured).map(|(b, m)| b * m).sum();
        let den: f64 = basis.iter().map(|b| b * b).sum();
        let amp = if den > 0.0 { num / den } else { 0.0 };
        let sse: f64 = basis
            .iter()
            .zip(&measured)
            .map(|(b, m)| (amp * b - m).powi(2))
            .sum();
        (sse, amp)
    };
    let (lo, hi) = if inp.map_mode == 3 {
        (0.05f64, 4.0f64)
    } else if inp.map_mode == 2 {
        (50.0, 6000.0)
    } else {
        (5.0, 3000.0)
    };
    let mut best_param = true_val;
    let mut best_sse = f64::MAX;
    for i in 0..240 {
        let param = lo * (hi / lo).powf(i as f64 / 239.0);
        let (sse, _) = fit_for(param);
        if sse < best_sse {
            best_sse = sse;
            best_param = param;
        }
    }
    // golden-section refine in log space around the grid best
    let mut a = (best_param * 0.85).ln();
    let mut b = (best_param * 1.18).ln();
    let gr = (5.0f64.sqrt() - 1.0) / 2.0;
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    for _ in 0..60 {
        if fit_for(c.exp()).0 < fit_for(d.exp()).0 {
            b = d;
            d = c;
            c = b - gr * (b - a);
        } else {
            a = c;
            c = d;
            d = a + gr * (b - a);
        }
    }
    let fitted = ((a + b) / 2.0).exp();
    let (_, amp) = fit_for(fitted);
    let points: Vec<(f64, f64, f64)> = xs
        .iter()
        .zip(&measured)
        .map(|(&x, &m)| (x, m, amp * model(x, fitted)))
        .collect();
    let err_pct = 100.0 * (fitted - true_val).abs() / true_val.max(1e-9);
    let _ = SEQ_DWI;
    (fitted, true_val, err_pct, points)
}

// ------------------------------------------------------------- GRAPPA ----

/// GRAPPA reconstruction: 8-coil acquisition, R-fold undersampling with
/// fully-sampled ACS centre lines. For each missing-line offset class and
/// target coil, kernel weights are calibrated by least squares on the ACS
/// region (sources: all coils x 5 kx offsets x the two nearest acquired
/// ky lines), then missing lines are synthesised in k-space and coils
/// combined with sensitivity weights. Returns (recon, coil-0 acquired
/// k-space, kernel calibration relative error %).
pub fn grappa_recon(
    clean_image: &[C],
    n: usize,
    inp: &Input,
    sigma_k: f64,
) -> (Vec<C>, Vec<C>, f64) {
    let r = (inp.undersample.round() as i64).clamp(2, 4);
    let sens = coil_sensitivities(n);
    let coils = sens.len();
    let acs_half = 16i64; // ACS lines |ky| < 16 fully sampled
    // acquire coil k-spaces
    let mut coil_k: Vec<Vec<C>> = Vec::with_capacity(coils);
    let mut acquired_mask = vec![false; n];
    for iy in 0..n {
        let ky = iy as i64 - n as i64 / 2;
        acquired_mask[iy] = ky.rem_euclid(r) == 0 || ky.abs() < acs_half;
    }
    for c in 0..coils {
        let coil_img: Vec<C> = (0..n * n).map(|i| clean_image[i] * sens[c][i]).collect();
        let full_k = fft::image_to_kspace(&coil_img, n);
        let mut rng = Rng(0x77C1_2E90_4A5B_13D6 ^ (c as u64).wrapping_mul(0x85EB_CA6B));
        let mut k = vec![C::default(); n * n];
        for iy in 0..n {
            if !acquired_mask[iy] {
                continue;
            }
            let mphase = if inp.motion > 0.0 {
                inp.motion * 1.4 * (2.0 * std::f64::consts::PI * 3.0 * iy as f64 / n as f64 + 1.0).sin()
            } else {
                0.0
            };
            for ix in 0..n {
                let idx = iy * n + ix;
                k[idx] = full_k[idx] * C::polar(1.0, mphase);
                if sigma_k > 0.0 {
                    k[idx] = k[idx] + C::new(rng.gaussian() * sigma_k, rng.gaussian() * sigma_k);
                }
            }
        }
        coil_k.push(k);
    }
    let coil0_acquired = coil_k[0].clone();
    // kernel geometry: source rows at ky - a and ky + (r - a) for offset
    // class a = ky mod r (a in 1..r), kx offsets -2..=2, all coils
    let kx_off: [i64; 5] = [-2, -1, 0, 1, 2];
    let n_src = coils * kx_off.len() * 2;
    let wrap = |v: i64| -> usize { v.rem_euclid(n as i64) as usize };
    let mut kernel_err = 0.0f64;
    let mut filled = coil_k.clone();
    for a in 1..r {
        // calibration equations from ACS lines with this offset class:
        // target points (ky_t, kx) where ky_t mod r == a, |ky_t| < acs_half- r
        // source rows must also lie inside ACS to be known during calibration
        let mut rows: Vec<(i64, i64)> = Vec::new(); // (ky_t, kx index)
        for iy in 0..n {
            let ky = iy as i64 - n as i64 / 2;
            if ky.rem_euclid(r) == a && ky.abs() < acs_half - r {
                for ix in 2..n - 2 {
                    rows.push((ky, ix as i64));
                }
            }
        }
        if rows.is_empty() {
            continue;
        }
        // build source matrix A (rows x n_src) once per offset class
        let src_val = |coil_k: &[Vec<C>], ky_t: i64, kx_i: i64, s: usize| -> C {
            let per_coil = kx_off.len() * 2;
            let c = s / per_coil;
            let rem = s % per_coil;
            let row_sel = rem / kx_off.len();
            let dky = if row_sel == 0 { -a } else { r - a };
            let dkx = kx_off[rem % kx_off.len()];
            coil_k[c][wrap(ky_t + dky + n as i64 / 2) * n + wrap(kx_i + dkx)]
        };
        // normal equations M = A^H A + lambda I (shared across target coils)
        let mut m_mat = vec![vec![C::default(); n_src]; n_src];
        for &(ky_t, kx_i) in &rows {
            let avec: Vec<C> = (0..n_src).map(|s| src_val(&coil_k, ky_t, kx_i, s)).collect();
            for i in 0..n_src {
                if avec[i].abs() == 0.0 {
                    continue;
                }
                for j in i..n_src {
                    m_mat[i][j] = m_mat[i][j] + avec[i].conj() * avec[j];
                }
            }
        }
        for i in 0..n_src {
            for j in 0..i {
                m_mat[i][j] = m_mat[j][i].conj();
            }
        }
        let trace: f64 = (0..n_src).map(|i| m_mat[i][i].re).sum();
        let lambda = trace / n_src as f64 * 1e-4 + 1e-12;
        for i in 0..n_src {
            m_mat[i][i] = m_mat[i][i] + C::new(lambda, 0.0);
        }
        let m_inv = invert_complex(&m_mat);
        // per target coil: weights w = M^-1 A^H b, then synthesise missing
        for c in 0..coils {
            let mut b_vec = vec![C::default(); n_src];
            for &(ky_t, kx_i) in &rows {
                let target = coil_k[c][wrap(ky_t + n as i64 / 2) * n + kx_i as usize];
                for s in 0..n_src {
                    b_vec[s] = b_vec[s] + src_val(&coil_k, ky_t, kx_i, s).conj() * target;
                }
            }
            let w: Vec<C> = (0..n_src)
                .map(|i| {
                    let mut sum = C::default();
                    for j in 0..n_src {
                        sum = sum + m_inv[i][j] * b_vec[j];
                    }
                    sum
                })
                .collect();
            // calibration residual on ACS targets
            let (mut err_e, mut true_e) = (0.0, 0.0);
            for &(ky_t, kx_i) in &rows {
                let mut pred = C::default();
                for s in 0..n_src {
                    pred = pred + w[s] * src_val(&coil_k, ky_t, kx_i, s);
                }
                let target = coil_k[c][wrap(ky_t + n as i64 / 2) * n + kx_i as usize];
                err_e += (pred - target).abs().powi(2);
                true_e += target.abs().powi(2);
            }
            if true_e > 0.0 {
                kernel_err = kernel_err.max(100.0 * (err_e / true_e).sqrt());
            }
            // synthesise all missing lines of this offset class
            for iy in 0..n {
                let ky = iy as i64 - n as i64 / 2;
                if ky.rem_euclid(r) != a || acquired_mask[iy] {
                    continue;
                }
                for ix in 0..n {
                    let mut pred = C::default();
                    for s in 0..n_src {
                        pred = pred + w[s] * src_val(&coil_k, ky, ix as i64, s);
                    }
                    filled[c][iy * n + ix] = pred;
                }
            }
        }
    }
    // coil combine: sensitivity-weighted
    let mut recon = vec![C::default(); n * n];
    let mut denom = vec![0.0f64; n * n];
    for c in 0..coils {
        let img = fft::kspace_to_image(&filled[c], n);
        for i in 0..n * n {
            recon[i] = recon[i] + sens[c][i].conj() * img[i];
            denom[i] += sens[c][i].abs().powi(2);
        }
    }
    for i in 0..n * n {
        if denom[i] > 1e-12 {
            recon[i] = recon[i] * (1.0 / denom[i]);
        }
    }
    (recon, coil0_acquired, kernel_err)
}

// ------------------------------------------- compressed sensing ----------

fn haar1d(a: &mut [C], inverse: bool) {
    let n = a.len();
    let mut tmp = vec![C::default(); n];
    if !inverse {
        let mut len = n;
        while len > 1 {
            let half = len / 2;
            for i in 0..half {
                let u = a[2 * i];
                let v = a[2 * i + 1];
                tmp[i] = (u + v) * std::f64::consts::FRAC_1_SQRT_2;
                tmp[half + i] = (u - v) * std::f64::consts::FRAC_1_SQRT_2;
            }
            a[..len].copy_from_slice(&tmp[..len]);
            len = half;
        }
    } else {
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            for i in 0..half {
                let s = a[i];
                let d = a[half + i];
                tmp[2 * i] = (s + d) * std::f64::consts::FRAC_1_SQRT_2;
                tmp[2 * i + 1] = (s - d) * std::f64::consts::FRAC_1_SQRT_2;
            }
            a[..len].copy_from_slice(&tmp[..len]);
            len *= 2;
        }
    }
}

fn haar2d(img: &mut [C], n: usize, inverse: bool) {
    let mut line = vec![C::default(); n];
    for y in 0..n {
        line.copy_from_slice(&img[y * n..(y + 1) * n]);
        haar1d(&mut line, inverse);
        img[y * n..(y + 1) * n].copy_from_slice(&line);
    }
    for x in 0..n {
        for y in 0..n {
            line[y] = img[y * n + x];
        }
        haar1d(&mut line, inverse);
        for y in 0..n {
            img[y * n + x] = line[y];
        }
    }
}

/// Compressed sensing: variable-density random k-space sampling (centre
/// fully sampled, density falling with |k|) at acceleration R, FISTA
/// reconstruction with Haar-wavelet soft-thresholding and exact data
/// consistency on sampled points. Returns (recon, acquired k-space,
/// iterations, lambda).
pub fn cs_recon(
    kspace: &[C],
    n: usize,
    inp: &Input,
    sigma_k: f64,
) -> (Vec<C>, Vec<C>, usize, f64) {
    let r_acc = inp.undersample.max(1.0);
    let mut rng = Rng(0xC51D_9A77_30BE_62F4);
    // variable-density mask: keep prob ~ min(1, c / (1+(kr/k0)^2)) scaled
    // so the mean keep fraction is ~1/R; centre disk always kept
    let mut mask = vec![false; n * n];
    let mut acquired = vec![C::default(); n * n];
    let k0 = n as f64 * 0.10;
    // normalisation: average of 1/(1+(kr/k0)^2) over grid ~ (k0^2/n^2)*ln(...)
    let base = (2.2 / r_acc).min(1.0);
    for iy in 0..n {
        for ix in 0..n {
            let kx = ix as f64 - n as f64 / 2.0;
            let ky = iy as f64 - n as f64 / 2.0;
            let kr = (kx * kx + ky * ky).sqrt();
            let p_keep = if kr < n as f64 * 0.06 {
                1.0
            } else {
                (base / (1.0 + (kr / k0).powi(2)) * 4.0).min(1.0)
            };
            let idx = iy * n + ix;
            if rng.uniform() < p_keep {
                mask[idx] = true;
                acquired[idx] = kspace[idx];
                if inp.motion > 0.0 {
                    let ph = inp.motion * 1.4
                        * (2.0 * std::f64::consts::PI * 3.0 * iy as f64 / n as f64 + 1.0).sin();
                    acquired[idx] = acquired[idx] * C::polar(1.0, ph);
                }
                if sigma_k > 0.0 {
                    acquired[idx] = acquired[idx]
                        + C::new(rng.gaussian() * sigma_k, rng.gaussian() * sigma_k);
                }
            }
        }
    }
    // FISTA: x_{k+1} = S_lambda( y + A^H (b - A y) ), A = mask o FFT
    let iterations = 100;
    let x0 = fft::kspace_to_image(&acquired, n);
    let max_mag = x0.iter().map(|c| c.abs()).fold(0.0f64, f64::max);
    let lambda = 0.020 * max_mag * r_acc.sqrt();
    let mut x = x0.clone();
    let mut y = x0;
    let mut t = 1.0f64;
    for _ in 0..iterations {
        // gradient step: y + IFFT(mask*(acquired - FFT(y)))
        let yk = fft::image_to_kspace(&y, n);
        let mut resid = vec![C::default(); n * n];
        for i in 0..n * n {
            if mask[i] {
                resid[i] = acquired[i] - yk[i];
            }
        }
        let grad = fft::kspace_to_image(&resid, n);
        let mut x_new: Vec<C> = y.iter().zip(&grad).map(|(a, b)| *a + *b).collect();
        // wavelet soft-threshold (keep coarse approximation unthresholded
        // by scaling threshold down for the lowpass quadrant)
        haar2d(&mut x_new, n, false);
        for iy in 0..n {
            for ix in 0..n {
                let idx = iy * n + ix;
                let lam = if ix < n / 8 && iy < n / 8 { lambda * 0.05 } else { lambda };
                let mag = x_new[idx].abs();
                if mag <= lam {
                    x_new[idx] = C::default();
                } else {
                    x_new[idx] = x_new[idx] * ((mag - lam) / mag);
                }
            }
        }
        haar2d(&mut x_new, n, true);
        let t_new = (1.0 + (1.0 + 4.0 * t * t).sqrt()) / 2.0;
        let beta = (t - 1.0) / t_new;
        y = x_new
            .iter()
            .zip(&x)
            .map(|(xn, xo)| *xn + (*xn - *xo) * beta)
            .collect();
        x = x_new;
        t = t_new;
    }
    // final data consistency projection
    let xk = fft::image_to_kspace(&x, n);
    let mut final_k = xk;
    for i in 0..n * n {
        if mask[i] {
            final_k[i] = acquired[i];
        }
    }
    let recon = fft::kspace_to_image(&final_k, n);
    (recon, acquired, iterations, lambda)
}

// ------------------------------------------------------- tractography ----

/// Deterministic streamline tractography through the fibre-orientation
/// field: seeds on a grid in white matter, RK2 integration both ways
/// following the principal eigenvector (doubled-angle interpolation),
/// stopping at FA < 0.25 or non-WM tissue.
/// Returns (points 200x64x2 in [-1,1] coords, lengths 200, count, mean len px).
pub fn tractography(
    angle_map: &[f64],
    fa_map: &[f64],
    tissue_map: &[f64],
    n: usize,
    crossing: bool,
) -> (Vec<f64>, Vec<f64>, usize, f64) {
    const MAX_TRACTS: usize = 200;
    const MAX_PTS: usize = 64;
    // doubled-angle vector field for smooth interpolation
    let field: Vec<(f64, f64)> = angle_map
        .iter()
        .map(|a| {
            let t = 2.0 * a.to_radians();
            (t.cos(), t.sin())
        })
        .collect();
    let sample = |x: f64, y: f64| -> Option<(f64, f64, f64, f64)> {
        // x,y in pixel coords; returns (dirx, diry, fa, tissue)
        if x < 1.0 || y < 1.0 || x > n as f64 - 2.0 || y > n as f64 - 2.0 {
            return None;
        }
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let dx = x - x0 as f64;
        let dy = y - y0 as f64;
        let (mut vx, mut vy, mut fa) = (0.0, 0.0, 0.0);
        for (ox, wx) in [(0usize, 1.0 - dx), (1, dx)] {
            for (oy, wy) in [(0usize, 1.0 - dy), (1, dy)] {
                let idx = (y0 + oy) * n + x0 + ox;
                let w = wx * wy;
                vx += field[idx].0 * w;
                vy += field[idx].1 * w;
                fa += fa_map[idx] * w;
            }
        }
        let tissue = tissue_map[y0 * n + x0];
        let mut ang = 0.5 * vy.atan2(vx);
        // crossing-fibre zones (centrum semiovale): two populations at
        // base angle and base+90. Single-tensor model averages them into
        // a wrong diagonal; two-tensor model keeps both (handled by the
        // integrator choosing the closer candidate, encoded here by
        // returning the base angle and letting continuity decide via
        // the perpendicular candidate check below).
        let nx = x / n as f64 * 2.0 - 1.0;
        let ny = y / n as f64 * 2.0 - 1.0;
        let in_crossing = ((nx.abs() - 0.38) / 0.20).powi(2)
            + ((ny + 0.05) / 0.28).powi(2)
            < 1.0;
        if in_crossing && !crossing {
            ang += std::f64::consts::FRAC_PI_4; // averaged tensor: wrong turn
        }
        Some((ang.cos(), ang.sin(), fa, tissue))
    };
    let mut data = vec![0.0f64; MAX_TRACTS * MAX_PTS * 2];
    let mut lengths = vec![0.0f64; MAX_TRACTS];
    let mut count = 0usize;
    let mut total_len = 0.0f64;
    let step = 0.8f64;
    'seeds: for sy in (4..n - 4).step_by(5) {
        for sx in (4..n - 4).step_by(5) {
            if count >= MAX_TRACTS {
                break 'seeds;
            }
            let idx = sy * n + sx;
            if tissue_map[idx] != 2.0 || fa_map[idx] < 0.5 {
                continue;
            }
            // integrate both directions from seed
            let mut halves: [Vec<(f64, f64)>; 2] = [Vec::new(), Vec::new()];
            for (half, sign) in halves.iter_mut().zip([1.0f64, -1.0]) {
                let (mut x, mut y) = (sx as f64, sy as f64);
                let mut prev_dir: Option<(f64, f64)> = None;
                for _ in 0..MAX_PTS / 2 {
                    let Some((mut dirx, mut diry, fa, tissue)) = sample(x, y) else {
                        break;
                    };
                    if fa < 0.25 || tissue != 2.0 {
                        break;
                    }
                    if let Some((px, py)) = prev_dir {
                        if dirx * px + diry * py < 0.0 {
                            dirx = -dirx;
                            diry = -diry;
                        }
                        if crossing {
                            // two-tensor: perpendicular population may be
                            // the one continuing this streamline
                            let (qx, qy) = (-diry, dirx);
                            let align_main = dirx * px + diry * py;
                            let align_perp = (qx * px + qy * py).abs();
                            if align_perp > align_main {
                                let sgn = if qx * px + qy * py < 0.0 { -1.0 } else { 1.0 };
                                dirx = qx * sgn;
                                diry = qy * sgn;
                            }
                        }
                    } else {
                        dirx *= sign;
                        diry *= sign;
                    }
                    // RK2 midpoint
                    let mx = x + dirx * step * 0.5;
                    let my = y + diry * step * 0.5;
                    if let Some((mut mdirx, mut mdiry, mfa, mtissue)) = sample(mx, my) {
                        if mfa < 0.25 || mtissue != 2.0 {
                            break;
                        }
                        if mdirx * dirx + mdiry * diry < 0.0 {
                            mdirx = -mdirx;
                            mdiry = -mdiry;
                        }
                        dirx = mdirx;
                        diry = mdiry;
                    }
                    x += dirx * step;
                    y += diry * step;
                    prev_dir = Some((dirx, diry));
                    half.push((x, y));
                }
            }
            let mut pts: Vec<(f64, f64)> = halves[1].iter().rev().copied().collect();
            pts.push((sx as f64, sy as f64));
            pts.extend(halves[0].iter().copied());
            if pts.len() < 8 {
                continue;
            }
            let len_px = pts.len() as f64 * step;
            total_len += len_px;
            lengths[count] = pts.len().min(MAX_PTS) as f64;
            for (i, &(x, y)) in pts.iter().take(MAX_PTS).enumerate() {
                let base = (count * MAX_PTS + i) * 2;
                data[base] = x / n as f64 * 2.0 - 1.0;
                data[base + 1] = y / n as f64 * 2.0 - 1.0;
            }
            // pad remainder with last point
            let last = pts[pts.len().min(MAX_PTS) - 1];
            for i in pts.len().min(MAX_PTS)..MAX_PTS {
                let base = (count * MAX_PTS + i) * 2;
                data[base] = last.0 / n as f64 * 2.0 - 1.0;
                data[base + 1] = last.1 / n as f64 * 2.0 - 1.0;
            }
            count += 1;
        }
    }
    let mean_len = if count > 0 { total_len / count as f64 } else { 0.0 };
    (data, lengths, count, mean_len)
}

// ------------------------------------------------- slice excitation ------

/// Slice profile of a windowed-sinc RF pulse (time-bandwidth product 4)
/// under the small-tip approximation: profile = FT of the RF envelope.
/// Returns (profile points 64x2 (z, amplitude), FWHM in thickness units,
/// crosstalk fraction for the given gap).
pub fn slice_profile(gap_pct: f64) -> (Vec<f64>, f64, f64) {
    // RF envelope sampled in time; profile via numeric FT
    let nt = 512;
    let tbw = 4.0;
    let rf: Vec<f64> = (0..nt)
        .map(|i| {
            let t = i as f64 / (nt - 1) as f64 * 2.0 - 1.0; // -1..1
            let x = tbw * t / 2.0;
            let sinc = if x.abs() < 1e-9 {
                1.0
            } else {
                (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
            };
            // Hamming window
            let w = 0.54 + 0.46 * (std::f64::consts::PI * t).cos();
            sinc * w
        })
        .collect();
    let profile_at = |z: f64| -> f64 {
        // z in slice-thickness units; frequency proportional to z
        let mut sum = 0.0;
        for (i, &r) in rf.iter().enumerate() {
            let t = i as f64 / (nt - 1) as f64 * 2.0 - 1.0;
            sum += r * (2.0 * std::f64::consts::PI * z * t * tbw / 2.0).cos();
        }
        sum / nt as f64
    };
    let mut pts = Vec::with_capacity(128);
    let mut raw: Vec<f64> = Vec::with_capacity(64);
    for i in 0..64 {
        let z = -2.0 + 4.0 * i as f64 / 63.0;
        raw.push(profile_at(z));
    }
    let peak = raw.iter().cloned().fold(0.0f64, f64::max);
    for (i, v) in raw.iter().enumerate() {
        let z = -2.0 + 4.0 * i as f64 / 63.0;
        pts.push(z);
        pts.push(v / peak);
    }
    // FWHM from the sampled profile
    let half = 0.5;
    let mut fwhm = 1.0;
    let above: Vec<f64> = (0..64)
        .filter(|&i| raw[i] / peak >= half)
        .map(|i| -2.0 + 4.0 * i as f64 / 63.0)
        .collect();
    if above.len() >= 2 {
        fwhm = above[above.len() - 1] - above[0];
    }
    // crosstalk: overlap of profile with neighbour shifted by 1+gap
    let d = 1.0 + gap_pct / 100.0;
    let (mut overlap, mut energy) = (0.0, 0.0);
    for i in 0..256 {
        let z = -2.0 + 4.0 * i as f64 / 255.0;
        let p0 = profile_at(z) / peak;
        let p1 = profile_at(z - d) / peak;
        overlap += p0 * p1;
        energy += p0 * p0;
    }
    let crosstalk = if energy > 0.0 { (overlap / energy).clamp(0.0, 1.0) } else { 0.0 };
    (pts, fwhm, crosstalk)
}
