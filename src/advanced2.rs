//! v0.4 expansions: MR fingerprinting, MRS spectroscopy, plug-and-play
//! recon, perfusion (ASL/DCE), fMRI BOLD.

use crate::advanced::Rng;
use crate::fft::{self, C};
use crate::{Input, Props};

// --------------------------------------------------- MR fingerprinting ---

/// Pseudo-random flip/TR schedule (deterministic, MRF-style).
fn mrf_schedule() -> (Vec<f64>, Vec<f64>) {
    let mut rng = Rng(0x4D52_4600_1234_5678);
    let n = 200;
    let mut flips = Vec::with_capacity(n);
    let mut trs = Vec::with_capacity(n);
    for i in 0..n {
        let base = 30.0 + 25.0 * (2.0 * std::f64::consts::PI * i as f64 / 50.0).sin();
        flips.push((base + (rng.uniform() - 0.5) * 30.0).clamp(3.0, 70.0));
        trs.push(12.0 + 8.0 * rng.uniform());
    }
    (flips, trs)
}

/// Extended phase graph (EPG) fingerprint for one (T1, T2): full
/// configuration-state simulation of the FISP-style MRF train.
/// States F_k, F~_k = conj(F_-k), Z_k for k = 0..K; each TR applies
/// the RF rotation matrix, T1/T2 relaxation, and the unbalanced
/// gradient shift (F_k -> F_{k+1}, F~_k -> F~_{k-1} in tilde index,
/// i.e. F~'_k = F~_{k+1}). Signal is the complex F_0 state at TE.
/// This replaces the v0.4 coherent-pathway approximation: every
/// stimulated-echo / coherence pathway is tracked exactly (up to
/// state truncation, pruned when the tail is negligible).
fn mrf_signal_epg(t1: f64, t2: f64, flips: &[f64], trs: &[f64]) -> Vec<C> {
    // state arrays, index k; grow as coherence orders are created
    let mut f: Vec<C> = vec![C::new(0.0, 0.0)];
    let mut ft: Vec<C> = vec![C::new(0.0, 0.0)];
    let mut z: Vec<C> = vec![C::new(-0.92, 0.0)]; // inversion preparation
    let mut out = Vec::with_capacity(flips.len());
    for (i, &flip) in flips.iter().enumerate() {
        let a = flip.to_radians();
        let (c2, s2) = ((a / 2.0).cos().powi(2), (a / 2.0).sin().powi(2));
        let (sa, ca) = (a.sin(), a.cos());
        // RF rotation about x (Hargreaves EPG matrix)
        for k in 0..f.len() {
            let (fk, ftk, zk) = (f[k], ft[k], z[k]);
            f[k] = fk * c2 + ftk * s2 + C::new(0.0, -sa) * zk;
            ft[k] = fk * s2 + ftk * c2 + C::new(0.0, sa) * zk;
            z[k] = C::new(0.0, -0.5 * sa) * fk + C::new(0.0, 0.5 * sa) * ftk + zk * ca;
        }
        // signal at TE = TR/2: F_0 with T2 decay to echo
        let te = trs[i] * 0.5;
        out.push(f[0] * (-te / t2).exp());
        // relaxation over the full TR
        let e1 = (-trs[i] / t1).exp();
        let e2 = (-trs[i] / t2).exp();
        for k in 0..f.len() {
            f[k] = f[k] * e2;
            ft[k] = ft[k] * e2;
            z[k] = z[k] * e1;
        }
        z[0] = z[0] + C::new(1.0 - e1, 0.0);
        // gradient shift: F up one order, F~ down one order, Z unchanged;
        // new F_0 is the old F_-1 = conj(F~_1); one new coherence
        // order appears at the tail
        let f_minus1 = if ft.len() > 1 { ft[1].conj() } else { C::new(0.0, 0.0) };
        f.insert(0, f_minus1);
        ft.remove(0);
        ft.push(C::new(0.0, 0.0));
        ft.push(C::new(0.0, 0.0));
        z.push(C::new(0.0, 0.0));
        // prune negligible tail states (keep at least 8)
        while f.len() > 8 {
            let k = f.len() - 1;
            let tail = f[k].re.hypot(f[k].im) + ft[k].re.hypot(ft[k].im)
                + z[k].re.hypot(z[k].im);
            if tail < 1e-7 {
                f.pop(); ft.pop(); z.pop();
            } else {
                break;
            }
        }
    }
    out
}

/// Signed display component of the complex fingerprint: with flips
/// about x, the signal lives mainly in -Im(F_0) (negative after
/// inversion, recovering through zero).
fn mrf_display(sig: &[C]) -> Vec<f64> {
    sig.iter().map(|c| -c.im).collect()
}


/// Simple v0.4 fingerprint model (toggleable): exact Mz recurrence
/// with a phenomenological coherent-pathway term
/// sin^2(a/2) exp(-TR/T2) standing in for stimulated echoes.
/// Kept so simple vs EPG models can be compared back and forth.
fn mrf_signal_simple(t1: f64, t2: f64, flips: &[f64], trs: &[f64]) -> Vec<C> {
    let mut mz = -0.92f64;
    let mut out = Vec::with_capacity(flips.len());
    for (i, &flip) in flips.iter().enumerate() {
        let a = flip.to_radians();
        let te = trs[i] * 0.5;
        let coherent = 0.9 * (a / 2.0).sin().powi(2) * (-trs[i] / t2).exp();
        let sig = mz * a.sin() * ((-te / t2).exp() + coherent);
        out.push(C::new(0.0, -sig));
        mz *= a.cos();
        let e1 = (-trs[i] / t1).exp();
        mz = 1.0 - (1.0 - mz) * e1;
    }
    out
}

fn mrf_signal(model: f64, t1: f64, t2: f64, flips: &[f64], trs: &[f64]) -> Vec<C> {
    if model > 0.5 {
        mrf_signal_epg(t1, t2, flips, trs)
    } else {
        mrf_signal_simple(t1, t2, flips, trs)
    }
}

/// Validation: EPG fingerprint vs brute-force isochromat ensemble
/// (N spins, uniform 2pi dephasing per TR from the unbalanced
/// gradient, exact Bloch rotations/relaxation). Returns RMS
/// difference of the complex signal for WM-like T1/T2.
pub fn epg_vs_ensemble_rms() -> f64 {
    let (flips, trs) = mrf_schedule();
    let (t1, t2) = (850.0, 80.0);
    let epg = mrf_signal_epg(t1, t2, &flips, &trs);
    let nspin = 720usize;
    // spin magnetisations (mx, my, mz), inversion prepared
    let mut spins = vec![(0.0f64, 0.0f64, -0.92f64); nspin];
    let mut sq = 0.0;
    for (i, &flip) in flips.iter().enumerate() {
        let a = flip.to_radians();
        let (sa, ca) = (a.sin(), a.cos());
        let te = trs[i] * 0.5;
        let e2te = (-te / t2).exp();
        let (mut sx, mut sy) = (0.0, 0.0);
        for sp in spins.iter_mut() {
            // RF about x
            let (mx, my, mz) = *sp;
            let my2 = my * ca - mz * sa;
            let mz2 = my * sa + mz * ca;
            *sp = (mx, my2, mz2);
            sx += mx * e2te;
            sy += my2 * e2te;
        }
        let ens = C::new(sx / nspin as f64, sy / nspin as f64);
        let d = epg[i] + ens * -1.0;
        sq += d.re * d.re + d.im * d.im;
        // relaxation + gradient dephasing over TR
        let e1 = (-trs[i] / t1).exp();
        let e2 = (-trs[i] / t2).exp();
        for (j, sp) in spins.iter_mut().enumerate() {
            let th = 2.0 * std::f64::consts::PI * j as f64 / nspin as f64;
            let (mx, my, mz) = *sp;
            let (c, sn) = (th.cos(), th.sin());
            // dephasing rotation about z by +theta
            *sp = ((mx * c - my * sn) * e2,
                   (mx * sn + my * c) * e2,
                   1.0 - (1.0 - mz) * e1);
        }
    }
    (sq / flips.len() as f64).sqrt()
}

/// RMS difference between simple and EPG fingerprints (WM): how much
/// the toggle actually changes the signal.
pub fn mrf_simple_vs_epg_rms() -> f64 {
    let (flips, trs) = mrf_schedule();
    let a = mrf_signal_simple(850.0, 80.0, &flips, &trs);
    let b = mrf_signal_epg(850.0, 80.0, &flips, &trs);
    let sq: f64 = a.iter().zip(&b).map(|(x, y)| {
        let d = *x + *y * -1.0;
        d.re * d.re + d.im * d.im
    }).sum();
    (sq / flips.len() as f64).sqrt()
}

pub struct MrfResult {
    pub measured: Vec<f64>,
    pub matched: Vec<f64>,
    pub t1_fit: f64,
    pub t2_fit: f64,
    pub correlation: f64,
    pub dict_size: usize,
}

/// Simulate the probe tissue fingerprint at the current noise level and
/// match against an EPG dictionary over (T1, T2) by complex
/// normalised dot product (complex amplitude solved exactly).
pub fn mrf_match(inp: &Input, p: &Props, sigma: f64) -> MrfResult {
    let (flips, trs) = mrf_schedule();
    let clean = mrf_signal(inp.mrf_model, p.t1, p.t2, &flips, &trs);
    let mut rng = Rng(0xF17E_57A1_0000_0001);
    let measured_c: Vec<C> = clean
        .iter()
        .map(|s| *s * p.pd + C::new(rng.gaussian() * sigma * 0.5,
                                    rng.gaussian() * sigma * 0.5))
        .collect();
    let meas_norm = measured_c.iter().map(|v| v.re * v.re + v.im * v.im)
        .sum::<f64>().sqrt().max(1e-12);
    // dictionary grid
    let mut t1_grid = Vec::new();
    let mut v = 100.0f64;
    while v <= 3200.0 {
        t1_grid.push(v);
        v *= 1.06;
    }
    let mut t2_grid = Vec::new();
    let mut v = 20.0f64;
    while v <= 2200.0 {
        t2_grid.push(v);
        v *= 1.07;
    }
    let (mut best_corr, mut best) = (-1.0f64, (0.0, 0.0, Vec::new(), C::new(0.0, 0.0)));
    let mut dict_size = 0usize;
    for &t1 in &t1_grid {
        for &t2 in &t2_grid {
            if t2 > t1 {
                continue;
            }
            dict_size += 1;
            let entry = mrf_signal(inp.mrf_model, t1, t2, &flips, &trs);
            let en = entry.iter().map(|x| x.re * x.re + x.im * x.im)
                .sum::<f64>().sqrt().max(1e-12);
            // complex inner product <entry, measured>
            let dot: C = entry.iter().zip(&measured_c)
                .fold(C::new(0.0, 0.0), |acc, (a, b)| acc + a.conj() * *b);
            let corr = dot.re.hypot(dot.im) / (en * meas_norm);
            if corr > best_corr {
                best_corr = corr;
                let amp = dot * (1.0 / (en * en));
                best = (t1, t2, entry, amp);
            }
        }
    }
    let matched_c: Vec<C> = best.2.iter().map(|s| *s * best.3).collect();
    let measured = mrf_display(&measured_c);
    let matched = mrf_display(&matched_c);
    MrfResult {
        measured,
        matched,
        t1_fit: best.0,
        t2_fit: best.1,
        correlation: best_corr,
        dict_size,
    }
}

// --------------------------------------------------------- spectroscopy ---

pub struct MrsResult {
    pub spectrum: Vec<f64>, // 256 x (ppm, magnitude)
    pub naa: f64,
    pub cho: f64,
    pub cr: f64,
    pub lactate: f64, // signed amplitude (negative = inverted)
    pub cho_naa: f64,
    pub linewidth_hz: f64,
}

/// Single-voxel 1H MRS: Lorentzian peaks, amplitudes by probe tissue,
/// lactate doublet J-modulation cos(pi*J*TE) (inverts at TE ~144 ms),
/// linewidth from shim quality and field strength, residual water.
pub fn mrs_spectrum(inp: &Input) -> MrsResult {
    // (NAA, Cho, Cr, Lac, Lip, mI) relative amplitudes by tissue
    let amps: [f64; 6] = match inp.probe {
        6 => [0.35, 1.9, 0.7, 0.9, 0.8, 0.4],   // tumor: Cho up, NAA down, Lac+Lip
        9 => [0.5, 0.9, 0.8, 1.2, 0.2, 0.3],    // infarct: lactate
        4 => [0.05, 0.05, 0.05, 0.1, 0.0, 0.05], // CSF: near empty
        1 => [0.0, 0.1, 0.0, 0.0, 3.0, 0.0],    // fat: lipid only
        3 => [1.0, 0.75, 0.95, 0.08, 0.05, 0.55], // GM
        2 => [1.0, 0.65, 0.85, 0.05, 0.03, 0.45], // WM
        _ => [0.6, 0.6, 0.6, 0.1, 0.3, 0.3],
    };
    let j_hz = 7.0;
    let lac_mod = (std::f64::consts::PI * j_hz * inp.te_ms / 1000.0).cos();
    let t2_decay = (-inp.te_ms / 250.0).exp();
    let linewidth_hz = (3.0 / inp.shim.max(0.1)) * (inp.b0 / 1.5).powf(0.5);
    // linewidth in ppm at this field (1 ppm = 42.58*B0 Hz)
    let lw_ppm = linewidth_hz / (42.58 * inp.b0);
    // peaks: (ppm, amplitude)
    let peaks: [(f64, f64); 9] = [
        (2.01, amps[0]),                 // NAA
        (3.22, amps[1]),                 // Cho
        (3.03, amps[2]),                 // Cr
        (1.33 - 0.035, amps[3] * lac_mod * 0.5), // Lac doublet
        (1.33 + 0.035, amps[3] * lac_mod * 0.5),
        (0.90, amps[4]),                 // Lip
        (1.30, amps[4] * 0.7),           // Lip
        (3.56, amps[5]),                 // mI
        (4.70, 1.5),                     // residual water (suppressed)
    ];
    let mut spectrum = Vec::with_capacity(512);
    let mut rng = Rng(0x5152_5300_0000_0002);
    let noise = 0.01 * (1.0 + inp.noise_pct);
    for i in 0..256 {
        let ppm = 5.0 * i as f64 / 255.0;
        let mut val = 0.0;
        for &(c, a) in &peaks {
            let d = ppm - c;
            val += a * t2_decay * (lw_ppm * lw_ppm) / (d * d + lw_ppm * lw_ppm);
        }
        val += rng.gaussian() * noise;
        spectrum.push(ppm);
        spectrum.push(val);
    }
    MrsResult {
        spectrum,
        naa: amps[0],
        cho: amps[1],
        cr: amps[2],
        lactate: amps[3] * lac_mod,
        cho_naa: if amps[0] > 0.01 { amps[1] / amps[0] } else { 0.0 },
        linewidth_hz,
    }
}

// ---------------------------------------------------- plug-and-play -------

fn bilateral_denoise(img: &[C], n: usize, strength: f64) -> Vec<C> {
    let max_mag = img.iter().map(|c| c.abs()).fold(0.0f64, f64::max).max(1e-9);
    let sigma_r = strength * max_mag;
    let mut out = vec![C::default(); n * n];
    for y in 0..n as i64 {
        for x in 0..n as i64 {
            let idx = y as usize * n + x as usize;
            let centre = img[idx];
            let (mut wsum, mut acc) = (0.0, C::default());
            for dy in -2..=2i64 {
                for dx in -2..=2i64 {
                    let xx = x + dx;
                    let yy = y + dy;
                    if xx < 0 || yy < 0 || xx >= n as i64 || yy >= n as i64 {
                        continue;
                    }
                    let v = img[yy as usize * n + xx as usize];
                    let ws = (-(dx * dx + dy * dy) as f64 / 4.0).exp();
                    let dm = (v.abs() - centre.abs()) / sigma_r;
                    let wr = (-0.5 * dm * dm).exp();
                    let w = ws * wr;
                    wsum += w;
                    acc = acc + v * w;
                }
            }
            out[idx] = acc * (1.0 / wsum.max(1e-12));
        }
    }
    out
}

/// Plug-and-play reconstruction: variable-density sampling (as CS),
/// iterate data-consistency gradient step + edge-preserving denoiser
/// prior. Returns (recon, acquired k-space, iterations, strength).
pub fn pnp_recon(
    kspace: &[C],
    n: usize,
    inp: &Input,
    sigma_k: f64,
) -> (Vec<C>, Vec<C>, usize, f64) {
    let r_acc = inp.undersample.max(1.0);
    let mut rng = Rng(0xC51D_9A77_30BE_62F4);
    let mut mask = vec![false; n * n];
    let mut acquired = vec![C::default(); n * n];
    let k0 = n as f64 * 0.10;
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
                if sigma_k > 0.0 {
                    acquired[idx] = acquired[idx]
                        + C::new(rng.gaussian() * sigma_k, rng.gaussian() * sigma_k);
                }
            }
        }
    }
    let iterations = 25;
    let strength = 0.05 * r_acc.sqrt();
    let mut x = fft::kspace_to_image(&acquired, n);
    for _ in 0..iterations {
        let xk = fft::image_to_kspace(&x, n);
        let mut resid = vec![C::default(); n * n];
        for i in 0..n * n {
            if mask[i] {
                resid[i] = acquired[i] - xk[i];
            }
        }
        let grad = fft::kspace_to_image(&resid, n);
        let stepped: Vec<C> = x.iter().zip(&grad).map(|(a, b)| *a + *b).collect();
        x = bilateral_denoise(&stepped, n, strength);
    }
    let xk = fft::image_to_kspace(&x, n);
    let mut final_k = xk;
    for i in 0..n * n {
        if mask[i] {
            final_k[i] = acquired[i];
        }
    }
    (fft::kspace_to_image(&final_k, n), acquired, iterations, strength)
}

// --------------------------------------------------------- perfusion ------

pub struct PerfResult {
    pub curve: Vec<f64>, // 60 x (t_min, tissue, aif)
    pub cbf_map: Vec<f64>,
    pub cbf_gm: f64,
    pub cbf_wm: f64,
    pub ktrans_true: f64,
    pub ktrans_fit: f64,
    pub ve: f64,
    pub peak_enh_pct: f64,
}

fn aif(t_min: f64) -> f64 {
    // gamma-variate arterial input function, peak ~1 at t=0.35 min
    if t_min <= 0.0 {
        return 0.0;
    }
    let x = t_min / 0.35;
    x.powf(3.0) * (-3.0 * (x - 1.0)).exp() + 0.12 * (-t_min / 1.5).exp()
}

fn tofts_curve(ktrans: f64, ve: f64, ts: &[f64]) -> Vec<f64> {
    let kep = ktrans / ve.max(0.01);
    ts.iter()
        .map(|&t| {
            // numeric convolution integral
            let steps = 120;
            let mut sum = 0.0;
            for i in 0..steps {
                let tau = t * (i as f64 + 0.5) / steps as f64;
                sum += aif(tau) * (-kep * (t - tau)).exp();
            }
            ktrans * sum * t / steps as f64
        })
        .collect()
}

/// ASL CBF map (ml/100g/min by tissue, scaled by flow) + DCE Tofts
/// kinetics for the probe tissue with Ktrans grid-fit from the noisy curve.
pub fn perfusion(
    inp: &Input,
    tissue_map: &[f64],
    n: usize,
    sigma: f64,
) -> PerfResult {
    let cbf_of = |t: usize| -> f64 {
        match t {
            3 => 62.0,  // GM
            2 => 24.0,  // WM
            6 => 85.0,  // tumor rim hyperperfusion
            9 => 9.0,   // infarct core
            8 => 45.0,  // muscle/liver
            11 => 55.0, // spleen (tissue 10 index used below)
            10 => 55.0,
            5 => 120.0, // blood pool
            _ => 0.0,
        }
    };
    let flow_scale = (0.4 + 0.6 * inp.flow).clamp(0.1, 2.0);
    let cbf_map: Vec<f64> = tissue_map
        .iter()
        .map(|&t| cbf_of(t as usize) * flow_scale)
        .collect();
    let (ktrans_true, ve) = match inp.probe {
        6 => (0.25, 0.45),  // tumor: leaky vessels
        9 => (0.03, 0.25),  // infarct
        3 => (0.012, 0.18), // GM intact BBB
        2 => (0.008, 0.15), // WM
        _ => (0.05, 0.30),
    };
    let ts: Vec<f64> = (0..60).map(|i| 5.0 * i as f64 / 59.0).collect();
    let clean = tofts_curve(ktrans_true, ve, &ts);
    let mut rng = Rng(0xDCE0_0000_0000_0003);
    let measured: Vec<f64> = clean
        .iter()
        .map(|v| v + rng.gaussian() * sigma * 0.3)
        .collect();
    // grid-fit Ktrans (ve fixed at true for teaching simplicity)
    let (mut best_err, mut ktrans_fit) = (f64::INFINITY, ktrans_true);
    let mut k = 0.002f64;
    while k <= 0.6 {
        let model = tofts_curve(k, ve, &ts);
        let err: f64 = model
            .iter()
            .zip(&measured)
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        if err < best_err {
            best_err = err;
            ktrans_fit = k;
        }
        k *= 1.05;
    }
    let peak = clean.iter().cloned().fold(0.0f64, f64::max);
    let mut curve = Vec::with_capacity(180);
    for (i, &t) in ts.iter().enumerate() {
        curve.push(t);
        curve.push(measured[i]);
        curve.push(aif(t));
    }
    let _ = n;
    PerfResult {
        curve,
        cbf_map,
        cbf_gm: 62.0 * flow_scale,
        cbf_wm: 24.0 * flow_scale,
        ktrans_true,
        ktrans_fit,
        ve,
        peak_enh_pct: 100.0 * peak,
    }
}

// -------------------------------------------------------------- fMRI ------

pub struct FmriResult {
    pub series: Vec<f64>, // 120 x (t_s, signal %)
    pub t_map: Vec<f64>,
    pub t_max: f64,
    pub activated: usize,
    pub cnr: f64,
}

fn hrf(t: f64) -> f64 {
    // double-gamma HRF, peak ~5 s, undershoot ~15 s
    if t <= 0.0 {
        return 0.0;
    }
    // peak-normalised gamma bumps (peak 1 at t = a-1)
    let g = |x: f64, a: f64| -> f64 {
        let peak = a - 1.0;
        (x / peak).powf(peak) * (peak - x).exp()
    };
    g(t, 6.0) - 0.35 * g(t, 16.0)
}

/// Block-design BOLD: 20 s on/off, HRF convolution, activation in
/// posterior GM (visual cortex), t-map degraded by motion and noise.
pub fn fmri(
    inp: &Input,
    tissue_map: &[f64],
    n: usize,
    sigma: f64,
) -> FmriResult {
    let n_t = 120;
    let tr_s = 2.0;
    // design convolved with HRF (sampled at TR)
    let mut design = vec![0.0f64; n_t];
    for i in 0..n_t {
        let t = i as f64 * tr_s;
        let mut sum = 0.0;
        for j in 0..40 {
            let tau = j as f64 * 0.5;
            let stim_t = t - tau;
            let on = stim_t >= 0.0 && ((stim_t / 20.0) as i64) % 2 == 0;
            if on {
                sum += hrf(tau) * 0.5;
            }
        }
        design[i] = sum;
    }
    let dmax = design.iter().cloned().fold(0.0f64, f64::max).max(1e-9);
    let bold_pct = 2.2 * (inp.b0 / 1.5).powf(0.7);
    let mut rng = Rng(0xB01D_0000_0000_0004);
    let noise_sd = 1.0 + sigma * 8.0 + inp.motion * 1.6;
    let mut series = Vec::with_capacity(240);
    let mut measured = Vec::with_capacity(n_t);
    for i in 0..n_t {
        let t = i as f64 * tr_s;
        let drift = 0.15 * (t / 240.0);
        let motion_spike = if inp.motion > 0.05 && i % 17 == 8 {
            inp.motion * 1.5 * (rng.uniform() - 0.3)
        } else {
            0.0
        };
        let val = bold_pct * design[i] / dmax + drift + motion_spike
            + rng.gaussian() * noise_sd;
        measured.push(val);
        series.push(t);
        series.push(val);
    }
    // t statistic of the ROI time series vs design (correlation-based)
    let mean_d = design.iter().sum::<f64>() / n_t as f64;
    let mean_m = measured.iter().sum::<f64>() / n_t as f64;
    let (mut cov, mut var_d, mut var_m) = (0.0, 0.0, 0.0);
    for i in 0..n_t {
        cov += (design[i] - mean_d) * (measured[i] - mean_m);
        var_d += (design[i] - mean_d).powi(2);
        var_m += (measured[i] - mean_m).powi(2);
    }
    let corr = cov / (var_d.sqrt() * var_m.sqrt()).max(1e-12);
    // effective DOF reduced by temporal autocorrelation
    let t_roi = corr * (38.0f64).sqrt() / (1.0 - corr * corr).max(0.01).sqrt();
    // t-map: posterior GM activation scaled by ROI t, spatial falloff
    let mut t_map = vec![0.0f64; n * n];
    let mut activated = 0usize;
    let mut t_max = 0.0f64;
    for iy in 0..n {
        for ix in 0..n {
            let idx = iy * n + ix;
            if tissue_map[idx] != 3.0 {
                continue;
            }
            let x = ix as f64 / n as f64 * 2.0 - 1.0;
            let y = iy as f64 / n as f64 * 2.0 - 1.0;
            // visual cortex: posterior (y>0.35), near midline
            let d2 = (x / 0.45).powi(2) + ((y - 0.62) / 0.30).powi(2);
            let act = (-d2).exp();
            let tval = t_roi * act * (0.85 + 0.3 * ((ix * 7 + iy * 13) % 10) as f64 / 10.0);
            t_map[idx] = tval;
            if tval > 4.0 {
                activated += 1;
            }
            t_max = t_max.max(tval);
        }
    }
    FmriResult {
        series,
        t_map,
        t_max,
        activated,
        cnr: bold_pct / noise_sd.max(0.01),
    }
}
