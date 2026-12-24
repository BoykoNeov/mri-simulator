//! v0.4 expansions: MR fingerprinting, MRS spectroscopy, plug-and-play
//! recon, perfusion (ASL/DCE), fMRI BOLD.

use crate::advanced::{acquire_masked, variable_density_mask, Rng};
use std::sync::OnceLock;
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
            if tail < 1e-5 {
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

/// One dictionary atom: (T1, T2, fingerprint, 1/norm).
struct Atom {
    t1: f64,
    t2: f64,
    sig: Vec<C>,
    inv_norm: f64,
}

/// The dictionary depends only on the signal model, so it is simulated
/// once per model and reused by every later match.
fn mrf_dictionary(model: f64) -> &'static [Atom] {
    static CACHE: [OnceLock<Vec<Atom>>; 2] = [OnceLock::new(), OnceLock::new()];
    CACHE[(model > 0.5) as usize].get_or_init(|| {
        let (flips, trs) = mrf_schedule();
        let grid = |lo: f64, hi: f64, f: f64| {
            std::iter::successors(Some(lo), move |v| Some(v * f)).take_while(move |v| *v <= hi)
        };
        let mut atoms = Vec::new();
        for t1 in grid(100.0, 5000.0, 1.06) {
            for t2 in grid(20.0, 2200.0, 1.07).take_while(|t2| *t2 <= t1) {
                let sig = mrf_signal(model, t1, t2, &flips, &trs);
                let norm = sig.iter().map(|c| c.re * c.re + c.im * c.im).sum::<f64>().sqrt();
                atoms.push(Atom { t1, t2, sig, inv_norm: 1.0 / norm.max(1e-12) });
            }
        }
        atoms
    })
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
    let dict = mrf_dictionary(inp.mrf_model);
    let (mut best_corr, mut best, mut best_dot) = (-1.0f64, &dict[0], C::default());
    for atom in dict {
        // complex inner product <entry, measured>
        let dot = atom.sig.iter().zip(&measured_c)
            .fold(C::default(), |acc, (a, b)| acc + a.conj() * *b);
        let corr = dot.abs() * atom.inv_norm / meas_norm;
        if corr > best_corr {
            (best_corr, best, best_dot) = (corr, atom, dot);
        }
    }
    let amp = best_dot * (best.inv_norm * best.inv_norm);
    let matched_c: Vec<C> = best.sig.iter().map(|s| *s * amp).collect();
    let measured = mrf_display(&measured_c);
    let matched = mrf_display(&matched_c);
    MrfResult {
        measured,
        matched,
        t1_fit: best.t1,
        t2_fit: best.t2,
        correlation: best_corr,
        dict_size: dict.len(),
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
/// lactate doublet split by J = 7 Hz with J-modulation cos(pi*J*TE)
/// (inverts at TE ~144 ms), linewidth = natural 1/(pi T2) + B0 spread
/// (ppm, so Hz grow with field), peak area conserved, residual water.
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
    // `shim` is the residual B0 inhomogeneity: larger = broader lines
    let linewidth_hz = 1.3 + 0.05 * inp.shim * 42.58 * inp.b0;
    // half width at half maximum in ppm (1 ppm = 42.58*B0 Hz)
    let lw_ppm = 0.5 * linewidth_hz / (42.58 * inp.b0);
    // Lorentzian area is conserved: height ~ 1/width (1 at 0.03 ppm)
    let height = 0.03 / lw_ppm;
    let half_j = 0.5 * j_hz / (42.58 * inp.b0);
    // peaks: (ppm, amplitude)
    let peaks: [(f64, f64); 9] = [
        (2.01, amps[0]),                 // NAA
        (3.22, amps[1]),                 // Cho
        (3.03, amps[2]),                 // Cr
        (1.33 - half_j, amps[3] * lac_mod * 0.5), // Lac doublet
        (1.33 + half_j, amps[3] * lac_mod * 0.5),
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
            val += a * height * t2_decay * (lw_ppm * lw_ppm) / (d * d + lw_ppm * lw_ppm);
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
    let mags: Vec<f64> = img.iter().map(|c| c.abs()).collect();
    let max_mag = mags.iter().fold(0.0f64, |a, &b| a.max(b)).max(1e-9);
    let spatial: [f64; 9] = std::array::from_fn(|d2| (-(d2 as f64) / 4.0).exp());
    let sigma_r = strength * max_mag;
    let mut out = vec![C::default(); n * n];
    for y in 0..n as i64 {
        for x in 0..n as i64 {
            let idx = y as usize * n + x as usize;
            let (mut wsum, mut acc) = (0.0, C::default());
            for dy in -2..=2i64 {
                for dx in -2..=2i64 {
                    let xx = x + dx;
                    let yy = y + dy;
                    if xx < 0 || yy < 0 || xx >= n as i64 || yy >= n as i64 {
                        continue;
                    }
                    let v = img[yy as usize * n + xx as usize];
                    let ws = spatial[(dx * dx + dy * dy) as usize];
                    let dm = (mags[yy as usize * n + xx as usize] - mags[idx]) / sigma_r;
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
    let mask = variable_density_mask(n, r_acc, &mut rng);
    let acquired = acquire_masked(kspace, &mask, n, inp.motion, sigma_k, &mut rng);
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
    // C_t(t) = Ktrans * int AIF(tau) exp(-kep (t - tau)) dtau, advanced
    // recursively (midpoint rule, 24 sub-steps per sample)
    const SUB: usize = 24;
    let kep = ktrans / ve.max(0.01);
    let (mut acc, mut t0) = (0.0, 0.0);
    ts.iter()
        .map(|&t| {
            let dt = (t - t0) / SUB as f64;
            let (decay, half) = ((-kep * dt).exp(), (-kep * dt * 0.5).exp());
            for i in 0..SUB {
                acc = acc * decay + aif(t0 + (i as f64 + 0.5) * dt) * half * dt;
            }
            t0 = t;
            ktrans * acc
        })
        .collect()
}

/// ASL CBF map (ml/100g/min by tissue, scaled by flow) + DCE Tofts
/// kinetics for the probe tissue with Ktrans grid-fit from the noisy curve.
pub fn perfusion(
    inp: &Input,
    tissue_map: &[f64],
    sigma: f64,
) -> PerfResult {
    let cbf_of = |t: usize| -> f64 {
        match t {
            3 => 62.0,  // GM
            2 => 24.0,  // WM
            6 => 85.0,  // tumor rim hyperperfusion
            9 => 9.0,   // infarct core
            8 => 45.0,  // muscle/liver
            10 => 55.0, // spleen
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
    pub series: Vec<f64>, // 120 x (t_s, signal %) of the peak voxel
    pub t_map: Vec<f64>,
    pub t_max: f64,
    pub activated: usize,
    pub cnr: f64,
}

fn hrf(t: f64) -> f64 {
    // canonical double-gamma HRF: peak ~5 s, undershoot ~15 s. Ratio 1/6
    // of the gamma densities = 0.095 of the peak-normalised bumps below.
    if t <= 0.0 {
        return 0.0;
    }
    // peak-normalised gamma bumps (peak 1 at t = a-1)
    let g = |x: f64, a: f64| -> f64 {
        let peak = a - 1.0;
        (x / peak).powf(peak) * (peak - x).exp()
    };
    g(t, 6.0) - 0.095 * g(t, 16.0)
}

/// Block-design BOLD: 20 s on/off, HRF convolution, activation in
/// posterior GM (visual cortex). Every GM voxel gets its own noisy time
/// series (AR(1) noise, shared motion spikes) and its own t-test, so false
/// positives and lost activations are real statistics, not a scaled mask.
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
        for j in 0..64 {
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
    // signal common to all voxels: scanner drift + motion spikes
    let common: Vec<f64> = (0..n_t)
        .map(|i| {
            let spike = if inp.motion > 0.05 && i % 17 == 8 {
                inp.motion * 1.5 * (rng.uniform() - 0.3)
            } else {
                0.0
            };
            0.15 * i as f64 / n_t as f64 + spike
        })
        .collect();
    // zero-mean, unit-norm regressor
    let mean_d = design.iter().sum::<f64>() / n_t as f64;
    let mut reg: Vec<f64> = design.iter().map(|d| d - mean_d).collect();
    let norm = reg.iter().map(|d| d * d).sum::<f64>().sqrt().max(1e-12);
    reg.iter_mut().for_each(|d| *d /= norm);
    // Bartlett: autocorrelated noise against a slow design has fewer
    // effective samples than time points
    let rho = 0.3;
    let rho_d: f64 = reg.windows(2).map(|w| w[0] * w[1]).sum();
    let n_eff = n_t as f64 * (1.0 - rho * rho_d) / (1.0 + rho * rho_d);
    let innovation = noise_sd * (1.0f64 - rho * rho).sqrt();
    let mut t_map = vec![0.0f64; n * n];
    let (mut activated, mut t_max) = (0usize, f64::NEG_INFINITY);
    let mut series_best = vec![0.0f64; n_t];
    let mut y = vec![0.0f64; n_t];
    for iy in 0..n {
        for ix in 0..n {
            let idx = iy * n + ix;
            if tissue_map[idx] != 3.0 {
                continue;
            }
            // visual cortex: posterior (y>0.35), near midline
            let px = ix as f64 / n as f64 * 2.0 - 1.0;
            let py = iy as f64 / n as f64 * 2.0 - 1.0;
            let [hx, hy, hz] = crate::reference_point(inp, px, py);
            let act = (-(hx / 0.45).powi(2) - ((hy - 0.80) / 0.30).powi(2) - (hz / 0.30).powi(2)).exp();
            let mut noise = rng.gaussian() * noise_sd;
            let (mut mean, mut dot, mut sq) = (0.0, 0.0, 0.0);
            for i in 0..n_t {
                y[i] = bold_pct * act * design[i] / dmax + common[i] + noise;
                noise = rho * noise + rng.gaussian() * innovation;
                mean += y[i];
                dot += y[i] * reg[i];
                sq += y[i] * y[i];
            }
            mean /= n_t as f64;
            let var = (sq - n_t as f64 * mean * mean).max(1e-12);
            let corr = dot / var.sqrt();
            let t = corr * ((n_eff - 2.0) / (1.0 - corr * corr).max(1e-6)).sqrt();
            t_map[idx] = t;
            activated += (t > 4.0) as usize;
            if t > t_max {
                t_max = t;
                series_best.copy_from_slice(&y);
            }
        }
    }
    let t_max = t_max.max(0.0); // no gray matter in this phantom slice
    let series = (0..n_t)
        .flat_map(|i| [i as f64 * tr_s, series_best[i]])
        .collect();
    FmriResult {
        series,
        t_map,
        t_max,
        activated,
        cnr: bold_pct / noise_sd.max(0.01),
    }
}
