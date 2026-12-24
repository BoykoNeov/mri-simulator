//! v0.5 expansions: QSM, cardiac cine, CEST/MT, low-field trade-offs,
//! hyperpolarized 13C, MR-guided focused ultrasound.

use crate::fft::{self, C};
use crate::Input;

// --------------------------------------------------------------- QSM -----

pub struct QsmResult {
    pub chi_map: Vec<f64>, // ppb, reconstructed
    pub wm_ppb: f64,
    pub iron_ppb: f64,
    pub calc_ppb: f64,
    pub cone_fraction: f64,
}

/// Quantitative susceptibility mapping: build a susceptibility
/// distribution (myelin WM diamagnetic, iron-rich deep nuclei,
/// calcification, deoxy blood), forward field via dipole kernel
/// D(k) = 1/3 - ky^2/k^2 in k-space, invert by thresholded k-space
/// division (TKD) — streaking from the magic-angle cone emerges.
/// The iron / calcification inclusions exist in the brain phantom only.
pub fn qsm(tissue_map: &[f64], n: usize, brain: bool) -> QsmResult {
    let mut chi_true = vec![0.0f64; n * n]; // ppm
    let mut iron_mask = vec![false; n * n];
    let mut calc_mask = vec![false; n * n];
    for iy in 0..n {
        for ix in 0..n {
            let idx = iy * n + ix;
            let x = ix as f64 / n as f64 * 2.0 - 1.0;
            let y = iy as f64 / n as f64 * 2.0 - 1.0;
            chi_true[idx] = match tissue_map[idx] as usize {
                2 => -0.020, // WM myelin
                3 => 0.010,  // GM
                5 => 0.080,  // deoxy blood
                6 => 0.030,  // lesion
                9 => 0.020,
                1 => 0.010,
                _ => 0.0,
            };
            // iron-rich deep nuclei (basal ganglia)
            let d_iron = ((x.abs() - 0.22) / 0.13).powi(2) + ((y - 0.02) / 0.16).powi(2);
            if brain && d_iron < 1.0 && tissue_map[idx] == 3.0 {
                chi_true[idx] = 0.120;
                iron_mask[idx] = true;
            }
            // calcification focus
            let d_calc = ((x - 0.45) / 0.07).powi(2) + ((y + 0.35) / 0.07).powi(2);
            if brain && d_calc < 1.0 && tissue_map[idx] > 0.5 {
                chi_true[idx] = -0.150;
                calc_mask[idx] = true;
            }
        }
    }
    // forward: field = IFFT( D(k) * FFT(chi) )
    let chi_c: Vec<C> = chi_true.iter().map(|&v| C::new(v, 0.0)).collect();
    let chi_k = fft::image_to_kspace(&chi_c, n);
    let dipole = |ix: usize, iy: usize| -> f64 {
        let kx = ix as f64 - n as f64 / 2.0;
        let ky = iy as f64 - n as f64 / 2.0;
        let k2 = kx * kx + ky * ky;
        if k2 < 1e-9 {
            0.0
        } else {
            1.0 / 3.0 - ky * ky / k2
        }
    };
    let field_k: Vec<C> = (0..n * n)
        .map(|i| chi_k[i] * dipole(i % n, i / n))
        .collect();
    // TKD inversion: divide where |D| > threshold, truncate inside cone
    let thresh = 0.15;
    let mut masked = 0usize;
    let recon_k: Vec<C> = (0..n * n)
        .map(|i| {
            let d = dipole(i % n, i / n);
            if d.abs() < thresh {
                masked += 1;
                field_k[i] * (d.signum() / thresh)
            } else {
                field_k[i] * (1.0 / d)
            }
        })
        .collect();
    let recon = fft::kspace_to_image(&recon_k, n);
    let chi_map: Vec<f64> = recon.iter().map(|c| c.re * 1000.0).collect(); // ppb
    let mean_mask = |mask: &[bool]| -> f64 {
        let (mut s, mut c) = (0.0, 0usize);
        for i in 0..n * n {
            if mask[i] {
                s += chi_map[i];
                c += 1;
            }
        }
        if c > 0 { s / c as f64 } else { 0.0 }
    };
    let wm_mask: Vec<bool> = tissue_map.iter().map(|&t| t == 2.0).collect();
    QsmResult {
        wm_ppb: mean_mask(&wm_mask),
        iron_ppb: mean_mask(&iron_mask),
        calc_ppb: mean_mask(&calc_mask),
        cone_fraction: masked as f64 / (n * n) as f64,
        chi_map,
    }
}

// ----------------------------------------------------------- cardiac -----

pub struct CardiacResult {
    pub image: Vec<f64>,
    pub ef_pct: f64,
    pub edv_ml: f64,
    pub esv_ml: f64,
    pub strain_pct: f64,
    pub hr_bpm: f64,
}

/// Short-axis cine frame: LV ring with phase-dependent contraction,
/// RV crescent, bright blood pool, myocardial tagging grid that
/// deforms with radial displacement. Volumes from cavity radius.
pub fn cardiac(inp: &Input, n: usize) -> CardiacResult {
    let phase = inp.cardiac_phase.clamp(0.0, 1.0);
    // contraction curve: systole peak at phase ~0.35
    let contract = (-((phase - 0.35) / 0.18).powi(2)).exp();
    let r_endo_dia = 0.34f64;
    let r_endo = r_endo_dia * (1.0 - 0.38 * contract);
    // myocardium is incompressible: wall area is conserved, which makes
    // the wall thicken as the cavity shrinks
    let r_epi_dia = r_endo_dia + 0.13;
    let r_epi = (r_endo * r_endo + r_epi_dia * r_epi_dia - r_endo_dia * r_endo_dia).sqrt();
    let mut image = vec![0.03f64; n * n];
    for iy in 0..n {
        for ix in 0..n {
            let idx = iy * n + ix;
            let x = ix as f64 / n as f64 * 2.0 - 1.0;
            let y = iy as f64 / n as f64 * 2.0 - 1.0;
            let r = (x * x + y * y).sqrt();
            let mut v = 0.03;
            if r < r_endo {
                v = 0.85; // blood pool
            } else if r < r_epi {
                v = 0.45; // myocardium
                // tagging grid: tags are written at end-diastole and move
                // with the tissue. Incompressibility gives the material
                // radius exactly: R^2 = r^2 + R_endo^2 - r_endo^2.
                let r_mat = (r * r + r_endo_dia * r_endo_dia - r_endo * r_endo).sqrt();
                let mx = x * r_mat / r;
                let my = y * r_mat / r;
                let tag = |c: f64| -> f64 {
                    let f = (c * 9.0).fract().abs();
                    if !(0.10..=0.90).contains(&f) { 0.45 } else { 1.0 }
                };
                v *= tag(mx) * tag(my);
            }
            // RV crescent on the left
            let rv_d = ((x + 0.52) / 0.20).powi(2) + ((y - 0.05) / 0.34).powi(2);
            if rv_d < 1.0 && r >= r_epi {
                v = if rv_d < 0.55 { 0.80 } else { 0.40 };
            }
            image[idx] = v;
        }
    }
    // volumes: cavity area x length (9 cm), scaled to typical EDV ~140 ml
    let area = |r: f64| std::f64::consts::PI * (r * 5.0).powi(2); // r in units of 5cm
    // Simpson-stack calibration: mid-ventricular area x effective length
    let edv = area(r_endo_dia) * 15.6;
    let r_endo_sys = r_endo_dia * (1.0 - 0.38);
    let esv = area(r_endo_sys) * 15.6;
    // peak circumferential strain of the mid-wall material ring, i.e. what
    // the tag grid shows (the endocardium shortens more, the epicardium less)
    let mid_dia = 0.5 * (r_endo_dia + r_epi_dia);
    let mid_sys = (mid_dia * mid_dia + r_endo_sys * r_endo_sys - r_endo_dia * r_endo_dia).sqrt();
    let strain_pct = 100.0 * (mid_sys / mid_dia - 1.0);
    let mut ef = 100.0 * (edv - esv) / edv;
    if inp.motion > 0.5 {
        // arrhythmia / gating failure corrupts EF estimate
        ef *= 1.0 - 0.35 * (inp.motion - 0.5);
    }
    CardiacResult {
        image,
        ef_pct: ef,
        edv_ml: edv,
        esv_ml: esv,
        strain_pct,
        hr_bpm: 65.0,
    }
}

// -------------------------------------------------------------- CEST -----

pub struct CestResult {
    pub zspec: Vec<f64>, // 128 x (offset ppm, Z)
    pub mtr_asym_pct: f64,
    pub mt_ratio: f64,
    pub z_min: f64,
}


/// Pools as (fraction, shift ppm, T1 s, T2 s, k pool->water /s), water first.
pub fn cest_pools(probe: usize, exchange_scale: f64) -> [(f64, f64, f64, f64, f64); 4] {
    let f_amide = match probe {
        6 => 0.0030, // tumor: elevated mobile protein/peptide
        3 => 0.0015,
        2 => 0.0012,
        9 => 0.0008,
        _ => 0.0006,
    };
    let f_mt = match probe {
        2 => 0.15, // WM semisolid fraction
        3 => 0.08,
        6 => 0.05,
        _ => 0.04,
    };
    [
        (1.0, 0.0, 1.2, 0.080, 0.0),
        (f_amide, 3.5, 1.0, 0.050, 40.0 * exchange_scale),
        (f_mt, 0.0, 1.0, 1.0e-5, 30.0 * exchange_scale),
        (0.001, -3.5, 1.0, 0.020, 15.0 * exchange_scale),
    ]
}

/// Bloch-McConnell Z-spectrum: steady state of the coupled Bloch
/// equations for water + amide (+3.5 ppm) + semisolid MT (broad,
/// T2 ~10 us) + NOE (-3.5 ppm) pools under CW saturation
/// (B1 = 1.5 uT), solved as a 12x12 linear system per offset.
/// Exchange obeys detailed balance (k_water->pool = k_pool->water
/// * f_pool). MTRasym emerges from pool fractions and exchange
/// rates, and grows with B0 as direct saturation recedes.
/// `exchange_scale` = 0 disables exchange (validation: only direct
/// water saturation remains, which has a closed form).
pub fn cest_bm_z(inp: &Input, exchange_scale: f64, offsets_ppm: &[f64]) -> Vec<f64> {
    let pools = cest_pools(inp.probe, exchange_scale);
    let w1 = 2.0 * std::f64::consts::PI * 42.58 * 1.5; // rad/s, B1=1.5 uT
    let mut out = Vec::with_capacity(offsets_ppm.len());
    for &off in offsets_ppm {
        let n = 12usize;
        let mut a = vec![vec![0.0f64; n + 1]; n]; // augmented
        for (pi, &(f, shift, t1, t2, kba)) in pools.iter().enumerate() {
            let om = 2.0 * std::f64::consts::PI * 42.58 * inp.b0 * (off - shift);
            let r = 3 * pi;
            a[r][r] = -1.0 / t2; a[r][r + 1] = om;
            a[r + 1][r] = -om; a[r + 1][r + 1] = -1.0 / t2; a[r + 1][r + 2] = w1;
            a[r + 2][r + 1] = -w1; a[r + 2][r + 2] = -1.0 / t1;
            a[r + 2][n] = -f / t1;
            if pi > 0 {
                let kab = kba * f; // water fraction = 1
                for c in 0..3 {
                    a[r + c][r + c] -= kba;
                    a[r + c][c] += kab;
                    a[c][r + c] += kba;
                    a[c][c] -= kab;
                }
            }
        }
        // Gaussian elimination with partial pivoting
        for col in 0..n {
            let mut piv = col;
            for row in col + 1..n {
                if a[row][col].abs() > a[piv][col].abs() { piv = row; }
            }
            a.swap(col, piv);
            let d = a[col][col];
            for row in col + 1..n {
                let factor = a[row][col] / d;
                if factor != 0.0 {
                    for k in col..=n {
                        let v = a[col][k] * factor;
                        a[row][k] -= v;
                    }
                }
            }
        }
        let mut x = vec![0.0f64; n];
        for row in (0..n).rev() {
            let mut sum = a[row][n];
            for k in row + 1..n { sum -= a[row][k] * x[k]; }
            x[row] = sum / a[row][row];
        }
        out.push(x[2].clamp(-0.1, 1.1)); // water Mz (M0 = 1)
    }
    out
}

/// The 128 plotted Z-spectrum offsets, -6 to +6 ppm.
pub fn cest_offsets() -> Vec<f64> {
    (0..128).map(|i| -6.0 + 12.0 * i as f64 / 127.0).collect()
}

/// RMS difference between the simple and Bloch-McConnell Z-spectra.
pub fn cest_simple_vs_bm_rms(inp: &Input) -> f64 {
    let simple = cest_simple(inp);
    let bm = cest_bm_z(inp, 1.0, &cest_offsets());
    let sq: f64 = (0..128).map(|i| {
        let d = simple.zspec[2 * i + 1] - bm[i];
        d * d
    }).sum();
    (sq / 128.0).sqrt()
}

/// Simple Z-spectrum (toggleable): direct water saturation + broad MT pool + amide (3.5 ppm,
/// elevated in tumor) + NOE (-3.5 ppm). MTRasym at 3.5 ppm.
fn cest_simple(inp: &Input) -> CestResult {
    let amide = match inp.probe {
        6 => 0.065, // tumor protein content
        9 => 0.020,
        3 => 0.035,
        2 => 0.030,
        _ => 0.015,
    };
    let mt_amp = match inp.probe {
        2 => 0.35, // WM bound pool
        3 => 0.28,
        6 => 0.18,
        _ => 0.12,
    };
    let z_at = |off: f64| -> f64 {
        let lor = |c: f64, w: f64, a: f64| a * w * w / ((off - c).powi(2) + w * w);
        1.0 - lor(0.0, 0.55, 0.85)      // direct saturation
            - lor(0.0, 6.0, mt_amp)     // broad MT
            - lor(3.5, 0.55, amide)     // amide CEST
            - lor(-3.5, 0.8, 0.025)     // NOE
            - lor(2.0, 0.4, 0.012)      // amine
    };
    let mut zspec = Vec::with_capacity(256);
    let mut z_min = 1.0f64;
    for i in 0..128 {
        let off = -6.0 + 12.0 * i as f64 / 127.0;
        let z = z_at(off).clamp(0.0, 1.0);
        z_min = z_min.min(z);
        zspec.push(off);
        zspec.push(z);
    }
    CestResult {
        mtr_asym_pct: 100.0 * (z_at(-3.5) - z_at(3.5)),
        mt_ratio: mt_amp,
        z_min,
        zspec,
    }
}

/// CEST dispatcher: cest_model 0 = simple Lorentzian sum,
/// 1 = Bloch-McConnell multi-pool exchange (default).
pub fn cest(inp: &Input) -> CestResult {
    if inp.cest_model < 0.5 {
        return cest_simple(inp);
    }
    let offsets = cest_offsets();
    let z = cest_bm_z(inp, 1.0, &offsets);
    // solved at exactly +-3.5 ppm: the plotted grid has no point there
    let label = cest_bm_z(inp, 1.0, &[-3.5, 3.5]);
    let mut zspec = Vec::with_capacity(256);
    let mut z_min = 1.0f64;
    for i in 0..128 {
        z_min = z_min.min(z[i]);
        zspec.push(offsets[i]);
        zspec.push(z[i]);
    }
    CestResult {
        mtr_asym_pct: 100.0 * (label[0] - label[1]),
        mt_ratio: match inp.probe { 2 => 0.15, 3 => 0.08, 6 => 0.05, _ => 0.04 },
        z_min,
        zspec,
    }
}

// --------------------------------------------------------- low field -----

/// (SNR rel to 1.5T, scan-time factor to match SNR, SAR rel, fat-water
/// chemical shift Hz) at the current B0.
pub fn lowfield(b0: f64) -> (f64, f64, f64, f64) {
    let snr_rel = (b0 / 1.5).powf(1.0); // ~linear in B0 (sample-noise regime)
    let time_factor = 1.0 / (snr_rel * snr_rel);
    let sar_rel = (b0 / 1.5).powi(2);
    let chem_hz = 3.5 * 42.58 * b0;
    (snr_rel, time_factor, sar_rel, chem_hz)
}

// ------------------------------------------------- hyperpolarized 13C ----

pub struct C13Result {
    pub curve: Vec<f64>, // 60 x (t_s, pyruvate, lactate)
    pub auc_ratio: f64,
    pub kpl: f64,
    pub polarization_pct: f64,
}

/// Hyperpolarized [1-13C]pyruvate -> lactate two-pool kinetics with
/// T1 decay and flip-angle depletion. Tumor kPL elevated (Warburg).
pub fn c13(inp: &Input) -> C13Result {
    let kpl = match inp.probe {
        6 => 0.050,
        9 => 0.012,
        3 => 0.018,
        2 => 0.010,
        _ => 0.015,
    };
    let t1p = 45.0; // s, pyruvate T1
    let t1l = 35.0;
    let flip_depl = 0.995f64; // per-second equivalent depletion
    let rp = kpl + 1.0 / t1p - flip_depl.ln();
    let rl = 1.0 / t1l - flip_depl.ln();
    let mut curve = Vec::with_capacity(180);
    let (mut auc_p, mut auc_l) = (0.0, 0.0);
    for i in 0..60 {
        let t = 90.0 * i as f64 / 59.0;
        let pyr = (-rp * t).exp();
        // analytic two-pool lactate
        let lac = if (rp - rl).abs() > 1e-9 {
            kpl / (rp - rl) * ((-rl * t).exp() - (-rp * t).exp())
        } else {
            kpl * t * (-rp * t).exp()
        };
        // trapezoid rule: half weight at both ends
        let w = if i == 0 || i == 59 { 0.5 } else { 1.0 };
        auc_p += w * pyr;
        auc_l += w * lac;
        curve.push(t);
        curve.push(pyr);
        curve.push(lac);
    }
    C13Result {
        auc_ratio: auc_l / auc_p.max(1e-9),
        kpl,
        polarization_pct: 35.0,
        curve,
    }
}

// ------------------------------------------------------------- MRgFUS ----

pub struct FusResult {
    pub temp_map: Vec<f64>, // degC absolute
    pub peak_temp_c: f64,
    pub cem43_min: f64,
    pub prf_phase_deg: f64,
    pub focus_fwhm_mm: f64,
}

/// MR-guided focused ultrasound: Gaussian focal heating at the lesion,
/// PRF thermometry phase shift (-0.01 ppm/degC), CEM43 thermal dose
/// for a 30 s sonication ramping to peak temperature.
pub fn fus(inp: &Input, n: usize) -> FusResult {
    let peak_rise = 24.0; // degC above 37
    let sigma = 0.045f64; // focal sigma in FOV units
    let focus = [0.35, -0.20, 0.0]; // reference-slice axes
    let mut temp_map = vec![37.0f64; n * n];
    for iy in 0..n {
        for ix in 0..n {
            let x = ix as f64 / n as f64 * 2.0 - 1.0;
            let y = iy as f64 / n as f64 * 2.0 - 1.0;
            let at = crate::reference_point(inp, x, y);
            let d2: f64 = (0..3).map(|i| (at[i] - focus[i]).powi(2)).sum();
            temp_map[iy * n + ix] = 37.0 + peak_rise * (-d2 / (2.0 * sigma * sigma)).exp();
        }
    }
    let peak_temp = 37.0 + peak_rise;
    // CEM43: integral of R^(43-T) dt, R=0.5 above 43, 0.25 below;
    // temperature ramps exponentially (tau 8 s) over 30 s sonication
    let mut cem43 = 0.0;
    let steps = 300;
    for i in 0..steps {
        let t = 30.0 * (i as f64 + 0.5) / steps as f64;
        let temp = 37.0 + peak_rise * (1.0 - (-t / 8.0).exp());
        let r: f64 = if temp >= 43.0 { 0.5 } else { 0.25 };
        cem43 += r.powf(43.0 - temp) * (30.0 / steps as f64) / 60.0;
    }
    // PRF phase: dphi = -0.01 ppm/C * gamma * B0 * TE
    let prf_phase_deg = -0.01e-6 * 42.58e6 * inp.b0 * (inp.te_ms / 1000.0)
        * peak_rise * 360.0;
    FusResult {
        temp_map,
        peak_temp_c: peak_temp,
        cem43_min: cem43,
        prf_phase_deg,
        focus_fwhm_mm: 2.355 * sigma * inp.fov_mm / 2.0,
    }
}
