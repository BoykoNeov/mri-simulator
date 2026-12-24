//! Validation anchors (`mri validate`). Every anchor says what kind of
//! evidence it is, because a pass means different things:
//!
//! - analytic: the simulator against a textbook formula or exact identity
//! - independent: against a second numerical method (see reference.rs), or
//!   recovery of a value that was put into the simulated data
//! - trend: "A beats B" as an inequality with a stated margin
//! - regression: a stored earlier result. It catches unintended changes and
//!   says nothing about whether the physics is right.

use crate::tse::Train;
use crate::advanced3::{self, cest_bm_z, cest_offsets, cest_pools};
use crate::bloch::{self, chem_shift_hz, ernst_angle_deg, ir_null_ti_ms, larmor_mhz, Pulse, Vec3};
use crate::fft::{self, C};
use crate::*;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Analytic,
    Independent,
    Trend,
    Regression,
}

impl Kind {
    pub const ALL: [Kind; 4] = [Kind::Analytic, Kind::Independent, Kind::Trend, Kind::Regression];

    pub fn label(self) -> &'static str {
        match self {
            Kind::Analytic => "analytic",
            Kind::Independent => "independent",
            Kind::Trend => "trend",
            Kind::Regression => "regression",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Check {
    Near { expected: f64, tol: f64 },
    AtLeast(f64),
    AtMost(f64),
}

impl Check {
    /// NaN never passes.
    pub fn passes(&self, model: f64) -> bool {
        match *self {
            Check::Near { expected, tol } => (model - expected).abs() <= tol,
            Check::AtLeast(limit) => model >= limit,
            Check::AtMost(limit) => model <= limit,
        }
    }
}

pub struct Anchor {
    pub kind: Kind,
    pub name: &'static str,
    pub model: f64,
    pub check: Check,
}

struct Anchors(Vec<Anchor>);

impl Anchors {
    fn near(&mut self, kind: Kind, name: &'static str, model: f64, expected: f64, tol: f64) {
        self.0.push(Anchor { kind, name, model, check: Check::Near { expected, tol } });
    }
    fn analytic(&mut self, name: &'static str, model: f64, expected: f64, tol: f64) {
        self.near(Kind::Analytic, name, model, expected, tol);
    }
    fn independent(&mut self, name: &'static str, model: f64, expected: f64, tol: f64) {
        self.near(Kind::Independent, name, model, expected, tol);
    }
    fn regression(&mut self, name: &'static str, model: f64, expected: f64, tol: f64) {
        self.near(Kind::Regression, name, model, expected, tol);
    }
    fn at_least(&mut self, name: &'static str, model: f64, limit: f64) {
        self.0.push(Anchor { kind: Kind::Trend, name, model, check: Check::AtLeast(limit) });
    }
    fn at_most(&mut self, name: &'static str, model: f64, limit: f64) {
        self.0.push(Anchor { kind: Kind::Trend, name, model, check: Check::AtMost(limit) });
    }
}

/// Position of the minimum of a unimodal function (golden-section search).
fn argmin(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> f64) -> f64 {
    let g = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..80 {
        let (a, b) = (hi - g * (hi - lo), lo + g * (hi - lo));
        if f(a) < f(b) { hi = b } else { lo = a }
    }
    0.5 * (lo + hi)
}

fn rel_rmse(img: &[f64], reference: &[f64]) -> f64 {
    let e: f64 = img.iter().zip(reference).map(|(a, b)| (a - b).powi(2)).sum();
    let t: f64 = reference.iter().map(|b| b * b).sum();
    (e / t).sqrt()
}

pub fn validate() -> Vec<Anchor> {
    let mut a = Anchors(Vec::new());
    bloch_and_signal(&mut a);
    turbo_spin_echo(&mut a);
    fourier(&mut a);
    reconstruction(&mut a);
    diffusion_and_mapping(&mut a);
    labs(&mut a);
    a.0
}

fn bloch_and_signal(a: &mut Anchors) {
    a.analytic("Larmor frequency at 3 T (MHz)", larmor_mhz(3.0), 127.732, 0.01);
    a.analytic("Fat-water shift at 1.5 T (Hz)", chem_shift_hz(1.5), 3.5 * 42.577 * 1.5, 0.1);
    a.analytic("Fat-water shift at 3 T (Hz)", chem_shift_hz(3.0), 3.5 * 42.577 * 3.0, 0.1);
    a.analytic("Fat-water period at 1.5 T (ms)", 1000.0 / chem_shift_hz(1.5), 4.474, 0.005);
    let up = Vec3::new(0.0, 0.0, 1.0);
    let m = bloch::free(Vec3::new(0.0, 0.0, 0.0), 850.0, 850.0, 80.0, 1.0, 0.0);
    a.analytic("Saturation recovery Mz(T1)", m.z, 1.0 - (-1.0f64).exp(), 1e-9);
    let m = bloch::free(bloch::rf_pulse(up, 180.0, 0.0), ir_null_ti_ms(850.0), 850.0, 80.0, 1.0, 0.0);
    a.analytic("Inversion null Mz(T1 ln2)", m.z, 0.0, 1e-9);
    a.analytic("CSF null TI / FLAIR (ms)", ir_null_ti_ms(4000.0), 2772.589, 0.01);
    a.analytic("Fat null TI / STIR (ms)", ir_null_ti_ms(280.0), 194.081, 0.01);
    let m = bloch::rf_pulse(up, 90.0, 0.0);
    a.analytic("90 deg pulse Mxy", m.mxy(), 1.0, 1e-12);
    a.analytic("90 deg pulse Mz", m.z, 0.0, 1e-12);
    let m = bloch::free(m, 80.0, 850.0, 80.0, 1.0, 0.0);
    a.analytic("T2 decay Mxy(TE=T2)", m.mxy(), (-1.0f64).exp(), 1e-9);
    // spin echo refocuses T2* dephasing: echo = exp(-TE/T2), FID = exp(-TE/T2*)
    let pulses = [
        Pulse { t_ms: 0.0, flip_deg: 90.0, phase_deg: 0.0, spoil: false },
        Pulse { t_ms: 40.0, flip_deg: 180.0, phase_deg: 90.0, spoil: false },
    ];
    let at_80 = |pulses: &[Pulse], spins: usize| {
        bloch::ensemble_signal(pulses, 80.0, 0.5, 850.0, 80.0, 20.0, 1.0, up, spins).last().map_or(f64::NAN, |s| s.1)
    };
    a.analytic("Spin-echo amplitude (T2=80,T2*=20,TE=80)", at_80(&pulses, 401), (-1.0f64).exp(), 1e-4);
    // the Lorentzian tails need many spins once the FID is this small
    a.analytic("FID amplitude at 80 ms (T2*=20)", at_80(&pulses[..1], 16001), (-4.0f64).exp(), 2e-4);

    let props = |tissue: u8, b0: f64| tissue_props(tissue as usize, b0, 0.0, 0.0);
    let wm = props(phantom::T_WM, 1.5);
    let csf = props(phantom::T_CSF, 1.5);
    let signal = |inp: &Input, p: &Props| sequence_signal(inp, p, 0.0, 0.0).0;

    // Ernst angle: the flip that really maximises the simulated GRE signal
    let gre = Input { seq: SEQ_GRE, tr_ms: 100.0, te_ms: 5.0, ..Default::default() };
    let best = argmin(1.0, 90.0, |flip| -signal(&Input { flip_deg: flip, ..gre }, &wm));
    a.independent("Ernst angle TR=100 T1=850 (deg)", ernst_angle_deg(100.0, 850.0), best, 0.01);
    let e1 = (-30.0f64 / 850.0).exp();
    let gre30 = Input { tr_ms: 30.0, ..gre };
    let ratio = signal(&Input { flip_deg: ernst_angle_deg(30.0, 850.0), ..gre30 }, &wm)
        / signal(&Input { flip_deg: 90.0, ..gre30 }, &wm);
    a.analytic("GRE Ernst/90deg signal (TR=30)", ratio, 1.0 / (1.0 - e1 * e1).sqrt(), 1e-6);

    let dwi = Input { seq: SEQ_DWI, tr_ms: 6000.0, te_ms: 90.0, ..Default::default() };
    let atten = |tissue| {
        let p = props(tissue, 1.5);
        signal(&Input { bvalue: 1000.0, ..dwi }, &p) / signal(&Input { bvalue: 0.0, ..dwi }, &p)
    };
    a.analytic("DWI b=1000 attenuation infarct/CSF",
        atten(phantom::T_INFARCT) / atten(phantom::T_CSF), (3.0f64 - 0.45).exp(), 1e-6);

    let pc = Input { seq: SEQ_PC, venc: 80.0, ..Default::default() };
    let (_, phase) = sequence_signal(&pc, &props(phantom::T_BLOOD, 1.5), 0.0, 80.0);
    a.analytic("Phase contrast phase at v=VENC (rad)", phase, PI, 1e-9);

    // bSSFP at the optimum flip = PD/2 * sqrt(T2/T1) for TR << T2
    let r = wm.t1 / wm.t2;
    let alpha = ((r - 1.0) / (r + 1.0)).acos().to_degrees();
    let ssfp = Input { seq: SEQ_BSSFP, flip_deg: alpha, tr_ms: 4.0, te_ms: 2.0, ..Default::default() };
    a.analytic("bSSFP optimum WM signal", signal(&ssfp, &wm), 0.5 * wm.pd / r.sqrt(), 2e-4);

    // FLAIR: search for the TI that nulls simulated CSF, compare with theory
    let ti_null = 4000.0 * (2.0 / (1.0 + (-9000.0f64 / 4000.0).exp())).ln();
    let flair = |ti| Input { seq: SEQ_IR, tr_ms: 9000.0, ti_ms: ti, te_ms: 120.0, ..Default::default() };
    a.analytic("FLAIR null TI at TR=9000 (ms)",
        argmin(500.0, 6000.0, |ti| signal(&flair(ti), &csf)), ti_null, 0.01);
    a.analytic("FLAIR CSF signal at null TI", signal(&flair(ti_null), &csf), 0.0, 1e-9);

    let px = simulate(&Input { b0: 3.0, bandwidth: 250.0, matrix: 64, noise_pct: 0.0, ..Default::default() }).header[4];
    a.analytic("Chemical shift px (3 T, 250 Hz/px)", px, 3.5 * 42.577 * 3.0 / 250.0, 0.001);
    a.regression("WM T1 ratio 3T/1.5T", props(phantom::T_WM, 3.0).t1 / wm.t1, 1.27456, 1e-4);
}

fn turbo_spin_echo(a: &mut Anchors) {
    let tse = Input { noise_pct: 0.0, matrix: 64, te_ms: 80.0, etl: 12.0, esp_ms: 10.0, refoc_deg: 180.0, ..Default::default() };
    let train = |inp: &Input| Train::of(inp).expect("turbo protocol");
    let wm = tissue_props(phantom::T_WM as usize, 1.5, 0.0, 0.0);
    // a lone refocusing pulse of angle a returns sin^2(a/2) of the signal
    let low = Input { refoc_deg: 120.0, ..tse };
    let still = Props { t1: 1e12, t2: 1e12, ..wm };
    a.analytic("TSE first echo, 150 deg pulse", train(&low).run(&still).0[0], 75f64.to_radians().sin().powi(2), 1e-9);
    let short = Input { tr_ms: 600.0, ..low };
    // whole train and steady-state Mz against brute-force isochromats
    let worst = |inp: &Input, p: &Props, stripes: bool| {
        let t = train(inp);
        let flips: Vec<f64> = (0..t.etl).map(|k| t.flip(k)).collect();
        let ti = (inp.seq == SEQ_IR).then_some(inp.ti_ms);
        let (mz, echoes) = reference::tse_isochromats(p.t1, p.t2, inp.tr_ms, t.esp, &flips, ti, stripes);
        let (ours, mz_end) = t.run(p);
        let mz_ours = t.mz_before_90(inp, p, mz_end);
        ours.iter().zip(&echoes).map(|(x, y)| (mz_ours * x - y).abs()).fold((mz_ours - mz).abs(), f64::max)
    };
    a.independent("TSE echoes vs isochromats, 180 deg", worst(&tse, &wm, false), 0.0, 1e-9);
    a.independent("TSE echoes vs isochromats, 120 deg", worst(&short, &wm, false), 0.0, 1e-9);
    a.at_most("TSE neglected inter-TR echoes, TR 600 (M0)", worst(&short, &wm, true), 0.003);
    let flair = Input { seq: SEQ_IR, tr_ms: 9000.0, ti_ms: 2300.0, etl: 16.0, refoc_deg: 140.0, ..tse };
    a.independent("TSE-FLAIR vs isochromats, CSF", worst(&flair, &tissue_props(4, 1.5, 0.0, 0.0), false), 0.0, 1e-9);
    let csf = tissue_props(phantom::T_CSF as usize, 1.5, 0.0, 0.0);
    let best = argmin(500.0, 6000.0, |ti_ms| sequence_signal(&Input { ti_ms, ..flair }, &csf, 0.0, 0.0).0);
    a.independent("TSE-FLAIR null TI (ms)", train(&flair).null_ti(flair.tr_ms, &csf), best, 0.01);
    // same TE, same tissue: stimulated echoes make low flips decay slower
    let at_te = |inp: &Input| sequence_signal(inp, &wm, 0.0, 0.0).0;
    let late = |inp: &Input| { let e = train(inp).run(&wm).0; e[11] / e[5] };
    a.at_least("TSE late/mid echo, 120 deg / 180 deg", late(&low) / late(&tse), 1.05);
    a.at_most("TSE WM signal at TE 80 / conventional SE", at_te(&tse) / at_te(&Input { etl: 1.0, ..tse }), 1.0);
    let (one, twelve) = (simulate(&Input { etl: 1.0, ..tse }), simulate(&tse));
    a.analytic("TSE scan time, ETL 1 / ETL 12", one.header[5] / twelve.header[5], 64.0 / 6.0, 1e-9);
    // centric order with a long train low-passes short-T2 tissue
    let blur = |etl| simulate(&Input { te_ms: 10.0, etl, ..tse }).stats2[14];
    a.at_least("TSE WM blur, short TE, ETL 24", blur(24.0), 1.2);
}

fn fourier(a: &mut Anchors) {
    let n = 64;
    let mut rng = Rng(12345);
    let img: Vec<C> = (0..n * n).map(|_| C::new(rng.gaussian(), rng.gaussian())).collect();
    let k = fft::image_to_kspace(&img, n);
    let back = fft::kspace_to_image(&k, n);
    let err = img.iter().zip(&back).map(|(x, y)| (*x - *y).abs()).fold(0.0f64, f64::max);
    a.analytic("FFT roundtrip max error", err, 0.0, 1e-9);
    let e_img: f64 = img.iter().map(|c| c.abs().powi(2)).sum();
    let e_k: f64 = k.iter().map(|c| c.abs().powi(2)).sum::<f64>() / (n * n) as f64;
    a.analytic("Parseval ratio", e_k / e_img, 1.0, 1e-9);
    let dc = k[(n / 2) * n + n / 2];
    let sum: C = img.iter().fold(C::default(), |s, c| s + *c);
    a.analytic("k-space DC = image sum (err)", (dc - sum).abs(), 0.0, 1e-6);
    let mut point = vec![C::default(); n * n];
    point[20 * n + 30] = C::new(1.0, 0.0);
    let kp = fft::image_to_kspace(&point, n);
    let (kmin, kmax) = kp.iter().map(|c| c.abs()).fold((f64::MAX, 0.0f64), |(lo, hi), v| (lo.min(v), hi.max(v)));
    a.analytic("Point source |k| flatness max/min", kmax / kmin, 1.0, 1e-9);
    // R=2 zero-fill folds a point to an equal-amplitude ghost
    let mut ka = kp;
    for (i, v) in ka.iter_mut().enumerate() {
        if (i / n) % 2 != (n / 2) % 2 {
            *v = C::default();
        }
    }
    let folded = fft::kspace_to_image(&ka, n);
    a.analytic("R=2 alias ghost / original",
        folded[(20 + n / 2) % n * n + 30].abs() / folded[20 * n + 30].abs(), 1.0, 1e-9);
    // Gibbs overshoot at a step edge: 8.95% in the continuous limit
    let m = 256;
    let step: Vec<C> = (0..m * m).map(|i| C::new(if i % m < m / 2 { 1.0 } else { 0.0 }, 0.0)).collect();
    let mut ks = fft::image_to_kspace(&step, m);
    for (i, v) in ks.iter_mut().enumerate() {
        if (i % m).abs_diff(m / 2) > 24 {
            *v = C::default();
        }
    }
    let peak = fft::kspace_to_image(&ks, m).iter().map(|c| c.re).fold(0.0f64, f64::max);
    a.analytic("Gibbs overshoot at step edge", peak - 1.0, 0.0895, 0.002);
}

/// Signal of the small enhancing nodule minus the white matter around it.
fn nodule_contrast(slice_mm: f64) -> f64 {
    let n = 256;
    let out = simulate(&Input {
        tr_ms: 500.0, te_ms: 12.0, gd: 1.0, noise_pct: 0.0, matrix: n, slice_mm,
        slice_pos_mm: phantom::NODULE[2] * phantom::MM_PER_UNIT, ..Default::default()
    });
    let pixel = |v: f64| ((v + 1.0) / 2.0 * n as f64) as usize;
    let (cx, cy) = (pixel(phantom::NODULE[0]), pixel(phantom::NODULE[1]));
    let at = |dx: i64, dy: i64| out.image[(cy as i64 + dy) as usize * n + (cx as i64 + dx) as usize];
    let far = [(9, 0), (-9, 0), (0, 9), (0, -9)].iter().map(|&(x, y)| at(x, y)).sum::<f64>() / 4.0;
    at(0, 0) - far
}

fn reconstruction(a: &mut Anchors) {
    a.analytic("EPI ghost ratio phi=0.22", advanced::epi_ghost_ratio(0.22), 0.11f64.tan(), 1e-9);
    let water = [C::new(0.6, 0.1), C::new(0.2, -0.05)];
    let fat = [C::new(0.3, 0.0), C::new(0.5, 0.2)];
    let df = [30.0, -45.0];
    let dixon = |est: &[f64]| advanced::dixon_separate(&water, &fat, &df, est, chem_shift_hz(1.5)).2;
    a.analytic("Dixon error, exact field map (%)", dixon(&df), 0.0, 1e-9);
    a.at_least("Dixon error, wrong field map (%)", dixon(&[0.0, 0.0]), 5.0);

    let base = Input { noise_pct: 0.0, matrix: 64, ..Default::default() };
    let alias = |over: Input| simulate(&over).header[26];
    let full = simulate(&base);
    let zf2 = alias(Input { undersample: 2.0, ..base });
    let zf4 = alias(Input { undersample: 4.0, ..base });
    // R=2 zero-fill by hand: average the full image with itself half a FOV away
    let n = 64;
    let fold: Vec<f64> = (0..n * n).map(|i| 0.5 * (full.image[i] + full.image[(i + n * n / 2) % (n * n)])).collect();
    a.independent("Zero-fill R=2 alias metric", zf2, rel_rmse(&fold, &full.image), 0.01);
    let sense = simulate(&Input { undersample: 2.0, recon: 1, ..base });
    a.independent("SENSE R=2 alias metric (noiseless)", sense.header[26], 0.0, 1e-3);
    // that noise really grows by g*sqrt(R) is measured in tests/science.rs
    a.regression("SENSE g-factor mean R=2", sense.header[56], 1.0312, 0.002);
    let grappa = simulate(&Input { undersample: 3.0, recon: 2, ..base });
    a.at_most("GRAPPA R=3 alias metric", grappa.header[26], 0.05);
    a.regression("GRAPPA kernel error (%)", grappa.stats2[0], 3.678, 0.05);
    let cs = alias(Input { undersample: 4.0, recon: 3, ..base });
    a.regression("CS R=4 alias metric", cs, 0.2563, 0.005);
    a.at_most("CS / zero-fill alias, R=4", cs / zf4, 0.6);
    let pnp = alias(Input { undersample: 4.0, recon: 4, ..base });
    a.regression("PnP R=4 alias metric", pnp, 0.1856, 0.005);
    a.at_most("PnP / zero-fill alias, R=4", pnp / zf4, 0.5);

    let radial = simulate(&Input { traj: 1, ..base });
    let spiral = simulate(&Input { traj: 2, ..base });
    a.independent("Radial/cartesian mean signal", radial.header[23] / full.header[23], 1.0, 0.02);
    a.independent("Spiral/cartesian mean signal", spiral.header[23] / full.header[23], 1.0, 0.02);
    a.at_least("Radial streak metric, R=3 / R=1",
        alias(Input { traj: 1, undersample: 3.0, ..base }) / radial.header[26], 1.5);
    // CG trajectory recon against Cartesian at 128, where circular k coverage
    // costs less resolution (guards the old DC-pedestal bug: mean preserved
    // but RMSE 0.13 and max crushed 3x)
    let b128 = Input { matrix: 128, ..base };
    let cart = simulate(&b128);
    let radial = simulate(&Input { traj: 1, ..b128 });
    let spiral = simulate(&Input { traj: 2, ..b128 });
    let r4 = simulate(&Input { traj: 1, undersample: 4.0, ..b128 });
    let err = rel_rmse(&radial.image, &cart.image);
    a.at_most("Radial R=1 rel RMSE vs cartesian", err, 0.08);
    a.at_most("Spiral R=1 rel RMSE vs cartesian", rel_rmse(&spiral.image, &cart.image), 0.08);
    a.at_least("Radial max/cartesian max", radial.header[24] / cart.header[24], 0.9);
    a.at_least("Radial RMSE, R=4 / R=1", rel_rmse(&r4.image, &cart.image) / err, 2.0);

    let (_, fwhm, crosstalk) = advanced::slice_profile(0.0);
    a.analytic("Slice profile FWHM (thickness)", fwhm, 1.0, 0.01);
    a.regression("Slice crosstalk, no gap", crosstalk, 0.1208, 0.002);
    a.at_most("Slice crosstalk, 100% gap / no gap", advanced::slice_profile(100.0).2 / crosstalk, 0.01);

    let vol = simulate(&Input { slices: 9.0, ..base });
    a.analytic("Volume slice count", vol.stats4[23], 9.0, 1e-9);
    // the end slice of the stack against a single scan at its position
    let single = simulate(&Input { slice_pos_mm: -24.0, ..base });
    let expected: Vec<f64> = single.image.iter().map(|v| v * vol.stats2[8]).collect(); // crosstalk
    a.independent("Volume end slice / single scan there", rel_rmse(&vol.volume[..4096], &expected), 0.0, 1e-9);
    a.at_least("Volume end slice differs from centre", rel_rmse(&vol.volume[..4096], &vol.volume[4 * 4096..5 * 4096]), 0.3);
    let snr = |slice_mm| simulate(&Input { noise_pct: 1.0, slice_mm, ..base }).header[7];
    a.analytic("SNR, 10 mm / 5 mm slice", snr(10.0) / snr(5.0), 2.0, 1e-9);
    let w = |u: f64| advanced::slice_weight(u);
    let (mut inside, mut all) = (0.0, 0.0);
    for i in 0..15_000 {
        let u = (i as f64 + 0.5) / 10_000.0 - 0.75;
        all += w(u);
        if (u * 20.0).abs() < phantom::NODULE_RADIUS * phantom::MM_PER_UNIT { inside += w(u) }
    }
    // the 6 mm nodule fills only part of a 20 mm slice
    a.independent("Nodule contrast, 20 mm / 1 mm slice", nodule_contrast(20.0) / nodule_contrast(1.0), inside / all, 0.015);
}

fn diffusion_and_mapping(a: &mut Anchors) {
    // axially symmetric tensor: FA^2 = 3s^2/(1+2s^2), lambda1 = MD(1+2s)
    let (l1, lp) = advanced::tensor_eigenvalues(0.80, 0.75);
    let s = 0.75 / (3.0 - 2.0 * 0.75f64.powi(2)).sqrt();
    a.analytic("DTI FA from eigenvalues (WM)", advanced::fa_from_eigenvalues(l1, lp, lp), 0.75, 1e-9);
    a.analytic("DTI lambda1 WM (1e-3 mm2/s)", l1, 0.80 * (1.0 + 2.0 * s), 1e-9);
    a.analytic("DTI ADC along fibre", advanced::directional_adc(0.80, 0.75, 0.0, 0.0), l1, 1e-9);
    a.analytic("DTI ADC across fibre", advanced::directional_adc(0.80, 0.75, 90.0, 0.0), lp, 1e-9);
    a.analytic("DTI mean ADC preserved", (l1 + 2.0 * lp) / 3.0, 0.80, 1e-9);

    let base = Input { noise_pct: 0.0, matrix: 64, ..Default::default() };
    let tract = simulate(&base);
    a.regression("Tractography streamline count", tract.stats2[3], 34.0, 1.0);
    a.regression("Tractography mean length (px)", tract.stats2[4], 14.05, 0.3);
    let fit = |map_mode| simulate(&Input { map_mode, ..base }).header[59];
    a.independent("T2 fit error noiseless (%)", fit(1), 0.0, 0.01);
    a.independent("T1 fit error noiseless (%)", fit(2), 0.0, 0.01);
    a.independent("ADC fit error noiseless (%)", fit(3), 0.0, 0.01);
}

fn labs(a: &mut Anchors) {
    let base = Input { noise_pct: 0.0, matrix: 64, ..Default::default() };
    // MR fingerprinting: recovered / true relaxation times
    let mrf = simulate(&Input { mrf: 1.0, ..base }).stats3;
    a.independent("MRF T1 recovered/true, WM", mrf[0] / mrf[2], 1.0, 0.03);
    a.independent("MRF T2 recovered/true, WM", mrf[1] / mrf[3], 1.0, 0.05);
    a.regression("MRF match correlation", mrf[4], 0.99994, 2e-4);
    a.independent("EPG vs isochromat ensemble RMS", advanced2::epg_vs_ensemble_rms(), 0.0, 1e-9);
    a.regression("MRF simple-vs-EPG fingerprint RMS", advanced2::mrf_simple_vs_epg_rms(), 0.0455, 0.001);
    let simple = simulate(&Input { mrf: 1.0, mrf_model: 0.0, ..base }).stats3;
    a.independent("MRF simple-model T1 recovered/true", simple[0] / simple[2], 1.0, 0.03);

    let mrs = |te_ms| simulate(&Input { mrs: 1.0, te_ms, probe: 6, ..base }).stats3;
    let (short, long) = (mrs(35.0), mrs(144.0));
    a.regression("MRS tumor Cho/NAA", short[10], 1.9 / 0.35, 1e-6);
    let j = |te: f64| (PI * 7.0 * te / 1000.0).cos();
    a.analytic("MRS lactate J-inversion, TE144/TE35", long[9] / short[9], j(144.0) / j(35.0), 1e-6);

    let perf = simulate(&Input { perf: 2, probe: 6, ..base }).stats3;
    a.independent("DCE Ktrans recovered/true", perf[18] / perf[17], 1.0, 0.01);
    a.regression("ASL CBF GM/WM ratio", perf[15] / perf[16], 62.0 / 24.0, 1e-6);

    let t_max = |motion| simulate(&Input { fmri: 1.0, matrix: 128, motion, ..base }).stats3[21];
    let still = t_max(0.0);
    a.at_least("fMRI t-max (no motion)", still, 5.0);
    a.at_most("fMRI t-max, motion / still", t_max(0.9) / still, 0.7);

    // QSM: the susceptibilities put into the phantom, which thresholded
    // inversion is known to underestimate somewhat
    let b128 = Input { matrix: 128, ..base };
    let qsm = simulate(&Input { qsm: 1.0, ..b128 }).stats4;
    a.at_least("QSM iron recovered/true (120 ppb)", qsm[1] / 120.0, 0.85);
    a.at_least("QSM calcification recovered/true (-150)", qsm[2] / -150.0, 0.85);
    a.independent("QSM WM recovered/true (-20 ppb)", qsm[0] / -20.0, 1.0, 0.05);

    // cardiac: ejection fraction measured by counting blood-pool pixels
    let pool = |cardiac_phase| {
        let r = advanced3::cardiac(&Input { cardiac_phase, ..base }, 256);
        r.image.iter().filter(|&&v| v == 0.85).count() as f64
    };
    let card = simulate(&Input { cardiac_phase: 0.35, ..b128 }).stats4;
    a.independent("Cardiac EF vs cine pixel count (%)", card[4], 100.0 * (1.0 - pool(0.35) / pool(1.0)), 0.5);
    a.regression("Cardiac EDV (ml)", card[5], 141.64, 0.1);

    cest(a, &base);

    let lf = simulate(&Input { b0: 0.55, ..base }).stats4;
    a.analytic("Low-field SNR rel 0.55T", lf[12], 0.55 / 1.5, 1e-9);
    a.analytic("Low-field time factor 0.55T", lf[13], (1.5f64 / 0.55).powi(2), 1e-9);

    let c13 = |probe| {
        let s = simulate(&Input { c13: 1.0, probe, ..base }).stats4;
        (s[16], reference::c13_auc_ratio(s[17], 45.0, 35.0, -(0.995f64.ln()), 90.0))
    };
    let (tumor, wm) = (c13(6), c13(2));
    a.independent("13C lactate/pyruvate AUC, tumor", tumor.0, tumor.1, 0.005);
    a.independent("13C lactate/pyruvate AUC, WM", wm.0, wm.1, 0.001);
    a.at_least("13C AUC ratio tumor/WM", tumor.0 / wm.0, 4.0);

    let fus = simulate(&Input { fus: 1.0, ..base }).stats4;
    a.regression("FUS peak temp (C)", fus[19], 61.0, 1e-6);
    a.independent("FUS CEM43 dose (min)", fus[20], reference::cem43_min(24.0, 8.0, 30.0), 10.0);
}

fn cest(a: &mut Anchors, base: &Input) {
    let offsets = cest_offsets();
    // whole Z-spectrum against time propagation, worst point
    let worst = |probe: usize, b0: f64| {
        let pools = cest_pools(probe, 1.0);
        let z = cest_bm_z(&Input { probe, b0, ..*base }, 1.0, &offsets);
        z.iter().zip(&offsets)
            .map(|(z, &o)| (z - reference::cest_water_mz(&pools, b0, 1.5, o)).abs())
            .fold(0.0, f64::max)
    };
    a.independent("CEST Z-spectrum vs time propagation, tumor", worst(6, 3.0), 0.0, 1e-6);
    a.independent("CEST Z-spectrum vs time propagation, WM", worst(2, 1.5), 0.0, 1e-6);
    let z = cest_bm_z(&Input { b0: 3.0, ..*base }, 0.0, &[2.0])[0];
    a.analytic("CEST direct saturation, no exchange", z,
        reference::direct_saturation_mz(1.2, 0.080, 3.0, 1.5, 2.0), 1e-9);
    let asym = |probe, b0, cest_model| {
        simulate(&Input { cest: 1.0, probe, b0, cest_model, ..*base }).stats4[9]
    };
    let (t15, t3) = (asym(6, 1.5, 1.0), asym(6, 3.0, 1.0));
    let pools = cest_pools(6, 1.0);
    let at = |o| reference::cest_water_mz(&pools, 3.0, 1.5, o);
    a.independent("CEST MTRasym tumor 3T (%)", t3, 100.0 * (at(-3.5) - at(3.5)), 1e-4);
    a.at_least("CEST MTRasym, tumor / WM", t15 / asym(2, 1.5, 1.0), 2.0);
    a.at_least("CEST MTRasym tumor, 3T / 1.5T", t3 / t15, 1.5);
    let tumor = Input { probe: 6, ..*base };
    a.regression("CEST simple-vs-BM Z RMS", advanced3::cest_simple_vs_bm_rms(&tumor), 0.4267, 0.002);
    a.regression("CEST simple-model MTRasym tumor (%)", asym(6, 1.5, 0.0), 4.0657, 0.01);
}

pub fn validate_report() -> (String, usize, usize) {
    let anchors = validate();
    let mut out = String::new();
    let mut passed = 0;
    for a in &anchors {
        let ok = a.check.passes(a.model);
        passed += ok as usize;
        let target = match a.check {
            Check::Near { expected, tol } => format!("expected {expected:>12.5}  tol {tol:.1e}"),
            Check::AtLeast(limit) => format!("at least {limit:>12.5}"),
            Check::AtMost(limit) => format!("at most  {limit:>12.5}"),
        };
        out.push_str(&format!("{} {:<11} {:<44} model {:>12.5}  {}\n",
            if ok { "PASS" } else { "FAIL" }, a.kind.label(), a.name, a.model, target));
    }
    let count = |k| anchors.iter().filter(|a| a.kind == k).count();
    let kinds: Vec<String> = Kind::ALL.iter().map(|&k| format!("{} {}", count(k), k.label())).collect();
    out.push_str(&format!("anchors by kind: {}\n", kinds.join(", ")));
    (out, passed, anchors.len())
}
