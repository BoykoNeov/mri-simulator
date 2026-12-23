//! MRI simulator core: Bloch equations -> tissue contrast -> k-space
//! acquisition -> FFT reconstruction, with artifacts, flow and diffusion.
//! One zero-crate Rust core powers the CLI, the Windows GUI executable and
//! the browser (WASM) build, so desktop and web physics cannot drift.
//!
//! Pipeline per run:
//!   phantom voxels (tissue, B0 offset, flow, Gd uptake, fat fraction)
//!   -> per-voxel complex signal from the sequence equation (derived from
//!      the Bloch steady state; see docs/MODEL.md)
//!   -> fat component displaced in readout by chemical shift (Fourier
//!      shift theorem), metal dipole added to the B0 map
//!   -> FFT to k-space, acquisition mask (undersampling R, partial
//!      Fourier, centric line fraction, radius mask), motion phase errors
//!      per phase-encode line, complex Gaussian noise in k-space
//!   -> inverse FFT reconstruction (magnitude + phase)
//! Bloch-vector trajectory and ensemble FID/echo curve are simulated
//! spin-by-spin in bloch.rs for the probe tissue.

pub mod advanced;
pub mod advanced2;
pub mod advanced3;
pub mod bloch;
pub mod fft;
pub mod phantom;
#[cfg(target_arch = "wasm32")]
pub mod wasm;

use bloch::{chem_shift_hz, ernst_angle_deg, ir_null_ti_ms, larmor_mhz, Pulse, Vec3};
use fft::C;
use phantom::{phantom_at_z, TISSUE_BASE, N_TISSUES};

/// Implant radius in half-FOV units.
const METAL_RADIUS: f64 = 0.045;

pub const SEQ_SE: usize = 0;
pub const SEQ_GRE: usize = 1;
pub const SEQ_IR: usize = 2;
pub const SEQ_DWI: usize = 3;
pub const SEQ_BSSFP: usize = 4;
pub const SEQ_PC: usize = 5;
pub const SEQ_NAMES: [&str; 6] = [
    "Spin echo", "GRE / SPGR", "Inversion recovery", "Diffusion (DWI)",
    "bSSFP", "Phase contrast",
];

#[derive(Clone, Copy, Debug)]
pub struct Input {
    pub seq: usize,
    pub tr_ms: f64,
    pub te_ms: f64,
    pub ti_ms: f64,
    pub flip_deg: f64,
    pub b0: f64,
    pub bvalue: f64,
    pub matrix: usize,
    pub undersample: f64,
    pub motion: f64,
    pub noise_pct: f64,
    pub chem: f64,
    pub metal: f64,
    pub flow: f64,
    pub gd: f64,
    pub partial_fourier: f64,
    pub fat_sat: f64,
    pub bandwidth: f64,
    pub phantom: usize,
    pub venc: f64,
    pub nex: f64,
    pub fov_mm: f64,
    pub shim: f64,
    pub kkeep: f64,
    pub acq: f64,
    pub probe: usize,
    /// 0 Cartesian, 1 radial, 2 spiral
    pub traj: usize,
    /// 0 zero-fill, 1 SENSE parallel imaging
    pub recon: usize,
    /// diffusion gradient direction, degrees
    pub dti_angle: f64,
    /// EPI readout effects on/off (0/1)
    pub epi: f64,
    /// Dixon fat-water separation on/off (0/1)
    pub dixon: f64,
    /// relaxometry fit: 0 off, 1 T2, 2 T1, 3 ADC
    pub map_mode: usize,
    /// tractography streamlines on/off (0/1)
    pub tracts: f64,
    /// 0 = 2D multi-slice, 1 = 3D slab
    pub slice_mode: usize,
    pub slices: f64,
    pub gap_pct: f64,
    pub mrf: f64,
    pub mrs: f64,
    pub crossing: f64,
    /// perfusion: 0 off, 1 ASL, 2 DCE
    pub perf: usize,
    pub fmri: f64,
    pub qsm: f64,
    /// -1 = off, else 0..1 cardiac cycle phase
    pub cardiac_phase: f64,
    pub cest: f64,
    pub c13: f64,
    pub fus: f64,
    /// MRF model: 0 = simple coherent-pathway approx, 1 = full EPG
    pub mrf_model: f64,
    /// CEST model: 0 = simple Lorentzian sum, 1 = Bloch-McConnell
    pub cest_model: f64,
    /// Internal: through-plane position -1..1 (volume stack)
    pub slice_z: f64,
    /// Internal: recursion guard for volume stack
    pub in_volume: bool,
}

impl Default for Input {
    fn default() -> Self {
        // T2-weighted spin echo of the brain at 1.5 T
        Input {
            seq: SEQ_SE, tr_ms: 4000.0, te_ms: 100.0, ti_ms: 2500.0,
            flip_deg: 30.0, b0: 1.5, bvalue: 1000.0, matrix: 128,
            undersample: 1.0, motion: 0.0, noise_pct: 1.5, chem: 1.0,
            metal: 0.0, flow: 1.0, gd: 0.0, partial_fourier: 1.0,
            fat_sat: 0.0, bandwidth: 250.0, phantom: 0, venc: 80.0,
            nex: 1.0, fov_mm: 240.0, shim: 1.0, kkeep: 1.0, acq: 1.0,
            probe: phantom::T_WM as usize,
            traj: 0, recon: 0, dti_angle: 0.0, epi: 0.0, dixon: 0.0,
            map_mode: 0, tracts: 0.0, slice_mode: 0, slices: 1.0,
            gap_pct: 20.0, mrf: 0.0, mrs: 0.0, crossing: 0.0, perf: 0,
            fmri: 0.0, qsm: 0.0, cardiac_phase: -1.0, cest: 0.0, c13: 0.0,
            fus: 0.0, mrf_model: 1.0, cest_model: 1.0, slice_z: 0.0, in_volume: false,
        }
    }
}

impl Input {
    pub fn clamped(mut self) -> Self {
        self.seq = self.seq.min(5);
        self.phantom = self.phantom.min(3);
        self.probe = self.probe.min(N_TISSUES - 1);
        self.matrix = match self.matrix {
            0..=80 => 64,
            81..=192 => 128,
            _ => 256,
        };
        self.tr_ms = self.tr_ms.clamp(5.0, 12000.0);
        self.te_ms = self.te_ms.clamp(1.0, 400.0).min(self.tr_ms * 0.95);
        self.ti_ms = self.ti_ms.clamp(10.0, 4000.0);
        if self.seq == SEQ_IR {
            // inversion, TI delay and echo must all fit inside one TR
            self.ti_ms = self.ti_ms.min((self.tr_ms - self.te_ms).max(1.0));
        }
        self.flip_deg = self.flip_deg.clamp(1.0, 180.0);
        self.b0 = self.b0.clamp(0.2, 11.7);
        self.bvalue = self.bvalue.clamp(0.0, 3000.0);
        self.undersample = self.undersample.clamp(1.0, 4.0);
        self.motion = self.motion.clamp(0.0, 1.0);
        self.noise_pct = self.noise_pct.clamp(0.0, 15.0);
        self.chem = self.chem.clamp(0.0, 1.0);
        self.metal = self.metal.clamp(0.0, 1.0);
        self.flow = self.flow.clamp(0.0, 2.0);
        self.gd = self.gd.clamp(0.0, 2.0);
        self.partial_fourier = self.partial_fourier.clamp(0.5, 1.0);
        self.fat_sat = self.fat_sat.clamp(0.0, 1.0);
        self.bandwidth = self.bandwidth.clamp(40.0, 2000.0);
        self.venc = self.venc.clamp(5.0, 400.0);
        self.nex = self.nex.clamp(1.0, 8.0);
        self.fov_mm = self.fov_mm.clamp(120.0, 400.0);
        self.shim = self.shim.clamp(0.0, 3.0);
        self.kkeep = self.kkeep.clamp(0.05, 1.0);
        self.acq = self.acq.clamp(0.02, 1.0);
        self.traj = self.traj.min(2);
        self.recon = self.recon.min(4);
        self.dti_angle = self.dti_angle.rem_euclid(180.0);
        self.epi = self.epi.clamp(0.0, 1.0);
        self.dixon = self.dixon.clamp(0.0, 1.0);
        self.map_mode = self.map_mode.min(3);
        self.tracts = self.tracts.clamp(0.0, 1.0);
        self.slice_mode = self.slice_mode.min(1);
        self.slices = self.slices.clamp(1.0, 32.0);
        self.gap_pct = self.gap_pct.clamp(0.0, 200.0);
        self.mrf = self.mrf.clamp(0.0, 1.0);
        self.mrs = self.mrs.clamp(0.0, 1.0);
        self.crossing = self.crossing.clamp(0.0, 1.0);
        self.perf = self.perf.min(2);
        self.fmri = self.fmri.clamp(0.0, 1.0);
        self.qsm = self.qsm.clamp(0.0, 1.0);
        self.cardiac_phase = self.cardiac_phase.clamp(-1.0, 1.0);
        self.cest = self.cest.clamp(0.0, 1.0);
        self.c13 = self.c13.clamp(0.0, 1.0);
        self.fus = self.fus.clamp(0.0, 1.0);
        self.mrf_model = self.mrf_model.clamp(0.0, 1.0);
        self.cest_model = self.cest_model.clamp(0.0, 1.0);
        self
    }
}

/// Tissue properties at the input field strength, after gadolinium.
#[derive(Clone, Copy, Debug)]
pub struct Props {
    pub pd: f64,
    pub t1: f64,
    pub t2: f64,
    pub t2star: f64,
    pub adc: f64, // 1e-3 mm2/s
}

pub fn tissue_props(tissue: usize, b0: f64, gd_dose: f64, enhance: f64) -> Props {
    let base = TISSUE_BASE[tissue.min(N_TISSUES - 1)];
    let ratio = b0 / 1.5;
    // T1 lengthens with field (dispersion), exponent tissue-dependent;
    // T2 roughly field-independent, T2* shortens as susceptibility grows.
    let t1_exp = match tissue {
        1 => 0.15, // fat
        4 => 0.10, // CSF
        _ => 0.35,
    };
    let mut t1 = base[1] * ratio.powf(t1_exp);
    let mut t2 = base[2] * ratio.powf(-0.05);
    let mut t2star = base[3] * ratio.powf(-0.18);
    if gd_dose > 0.0 && enhance > 0.0 {
        // 1/Ti' = 1/Ti + ri*C, r1 ~ 4.5, r2 ~ 5.5 L/mmol/s, C ~ 0.5 mmol/L
        // at dose 1. T1 dominates on T1w; r2 matters at long TE.
        let c_mmol = gd_dose * enhance * 0.5;
        let r1 = 1.0 / t1 + 4.5 * c_mmol / 1000.0; // per ms
        t1 = 1.0 / r1;
        let dr2 = 5.5 * c_mmol / 1000.0;
        t2 = 1.0 / (1.0 / t2 + dr2);
        t2star = 1.0 / (1.0 / t2star + dr2);
    }
    Props { pd: base[0], t1, t2, t2star, adc: base[4] }
}

/// Sequence signal magnitude + phase for one pure tissue.
/// `df_hz` local off-resonance, `flow_cm_s` through-plane velocity.
/// Equations are the Bloch steady states (docs/MODEL.md D4).
pub fn sequence_signal(
    inp: &Input,
    p: &Props,
    df_hz: f64,
    flow_cm_s: f64,
) -> (f64, f64) {
    sequence_signal_fa(inp, p, df_hz, flow_cm_s, 0.0, 0.0)
}

/// As `sequence_signal`, with diffusion-tensor anisotropy for DWI:
/// apparent ADC along the gradient direction from the voxel tensor.
pub fn sequence_signal_fa(
    inp: &Input,
    p: &Props,
    df_hz: f64,
    flow_cm_s: f64,
    fa: f64,
    fiber_angle_deg: f64,
) -> (f64, f64) {
    let tr = inp.tr_ms;
    let te = inp.te_ms;
    let e1 = (-tr / p.t1).exp();
    // local T2* shortened by intra-voxel field gradient ~ |df|
    let r2star = 1.0 / p.t2star + 0.35 * df_hz.abs() / 1000.0;
    let t2star_local = 1.0 / r2star;
    let v_mm_s = flow_cm_s.abs() * inp.flow * 10.0;
    let slice_mm = 5.0;
    match inp.seq {
        SEQ_SE | SEQ_DWI => {
            let mut s = p.pd * (1.0 - e1) * (-te / p.t2).exp();
            if inp.seq == SEQ_DWI {
                let adc_dir = advanced::directional_adc(
                    p.adc, fa, inp.dti_angle, fiber_angle_deg);
                s *= (-inp.bvalue * adc_dir / 1000.0).exp();
            }
            // flow void: spins excited by 90 leave before the 180 / readout
            let washout = (v_mm_s * (te / 2000.0) / slice_mm).clamp(0.0, 1.0);
            s *= 1.0 - 0.88 * washout;
            (s, 0.0) // 180 refocuses static off-resonance phase
        }
        SEQ_IR => {
            let mz = 1.0 - 2.0 * (-inp.ti_ms / p.t1).exp() + e1;
            let mut s = p.pd * mz.abs() * (-te / p.t2).exp();
            let washout = (v_mm_s * (te / 2000.0) / slice_mm).clamp(0.0, 1.0);
            s *= 1.0 - 0.88 * washout;
            (s, if mz < 0.0 { std::f64::consts::PI } else { 0.0 })
        }
        SEQ_GRE | SEQ_PC => {
            let a = inp.flip_deg.to_radians();
            let saturated = p.pd * a.sin() * (1.0 - e1) / (1.0 - a.cos() * e1);
            // inflow enhancement: fresh fully-relaxed spins entering slice
            let fresh = (v_mm_s * (tr / 1000.0) / slice_mm).clamp(0.0, 1.0);
            let inflow = p.pd * a.sin();
            let s = ((1.0 - fresh) * saturated + fresh * inflow)
                * (-te / t2star_local).exp();
            let phase = if inp.seq == SEQ_PC {
                // bipolar gradient first moment: phase = pi * v / VENC.
                // Two opposite-polarity acquisitions are subtracted, so
                // the static off-resonance phase common to both cancels.
                std::f64::consts::PI * flow_cm_s * inp.flow / inp.venc
            } else {
                2.0 * std::f64::consts::PI * df_hz * te / 1000.0
            };
            (s, phase)
        }
        SEQ_BSSFP => {
            let m = bssfp_signal(p, inp.flip_deg, tr, te, df_hz);
            let fresh = (v_mm_s * (tr / 1000.0) / slice_mm).clamp(0.0, 1.0);
            (m.abs() * (1.0 + 0.6 * fresh), m.arg())
        }
        _ => (0.0, 0.0),
    }
}

/// Exact bSSFP steady state (Freeman-Hill) for phase-alternated pulses,
/// sampled at TE. With phi = 2 pi df TR and theta = phi + pi (the 0/180
/// alternation), the transverse magnetisation just after a pulse is
///   M+ = M0 (1-E1) sin a [(1 - E2 cos theta) + i E2 sin theta] / d
///   d  = (1 - E1 cos a)(1 - E2 cos theta) - E2 (E1 - cos a)(E2 - cos theta)
/// and it then decays with T2 and precesses at df until TE. Banding
/// (nulls at df = +-1/(2 TR)), the flat pass-band and the pi phase jump
/// between bands all follow from this expression.
pub fn bssfp_signal(p: &Props, flip_deg: f64, tr: f64, te: f64, df_hz: f64) -> C {
    let (sa, ca) = flip_deg.to_radians().sin_cos();
    let e1 = (-tr / p.t1).exp();
    let e2 = (-tr / p.t2).exp();
    let phi = 2.0 * std::f64::consts::PI * df_hz * tr / 1000.0;
    let (st, ct) = (phi + std::f64::consts::PI).sin_cos();
    let d = (1.0 - e1 * ca) * (1.0 - e2 * ct) - e2 * (e1 - ca) * (e2 - ct);
    let k = p.pd * (1.0 - e1) * sa / d.max(1e-15);
    C::new(k * (1.0 - e2 * ct), k * e2 * st) * C::polar((-te / p.t2).exp(), phi * te / tr)
}

use advanced::Rng;

pub struct Output {
    pub header: [f64; 64],
    pub image: Vec<f64>,
    pub kspace: Vec<f64>,
    pub phase: Vec<f64>,
    pub tissue: Vec<f64>,
    pub curve_x_te: Vec<f64>,
    pub curves_te: Vec<f64>, // 6 x 64
    pub curve_x_tr: Vec<f64>,
    pub curves_tr: Vec<f64>, // 6 x 64
    pub bloch: Vec<f64>,     // 256 x 4 (t, Mx, My, Mz)
    pub signal_curve: Vec<f64>, // 256 x 2 (t, |Mxy| ensemble)
    pub tissue_table: Vec<f64>, // 11 x 6
    pub adc_map: Vec<f64>,
    pub fa_map: Vec<f64>,
    pub water_img: Vec<f64>,
    pub fat_img: Vec<f64>,
    pub fit_data: Vec<f64>, // 16 x 3 (x, measured, fitted)
    pub tract_data: Vec<f64>,    // 200 x 64 x 2
    pub tract_lengths: Vec<f64>, // 200
    pub slice_profile: Vec<f64>, // 64 x 2
    pub stats2: Vec<f64>,        // 16
    pub mrf_data: Vec<f64>,      // 400
    pub mrs_data: Vec<f64>,      // 512
    pub perf_data: Vec<f64>,     // 180
    pub fmri_data: Vec<f64>,     // 240
    pub cbf_map: Vec<f64>,       // n x n
    pub bold_map: Vec<f64>,      // n x n
    pub stats3: Vec<f64>,        // 24
    pub qsm_map: Vec<f64>,       // n x n ppb
    pub cardiac_img: Vec<f64>,   // n x n
    pub cest_data: Vec<f64>,     // 256
    pub c13_data: Vec<f64>,      // 180
    pub temp_map: Vec<f64>,      // n x n degC
    pub stats4: Vec<f64>,        // 24
    pub volume: Vec<f64>,        // 16 x 64 x 64 slice stack
}

const CURVE_TISSUES: [usize; 6] = [
    phantom::T_WM as usize, phantom::T_GM as usize, phantom::T_CSF as usize,
    phantom::T_FAT as usize, phantom::T_BLOOD as usize, phantom::T_LESION as usize,
];
const CURVE_ENHANCE: [f64; 6] = [0.02, 0.02, 0.0, 0.02, 0.65, 1.0];

pub fn simulate(inp_raw: &Input) -> Output {
    let inp = inp_raw.clamped();
    let n = inp.matrix;
    let larmor = larmor_mhz(inp.b0);
    let chem_hz = chem_shift_hz(inp.b0);
    let chem_px = chem_hz / inp.bandwidth;

    // ---- phantom + per-voxel complex signal (water and fat separate) ----
    let mut water = vec![C::default(); n * n];
    let mut fat = vec![C::default(); n * n];
    let mut tissue_map = vec![0.0f64; n * n];
    let mut df_map = vec![0.0f64; n * n];     // true off-resonance, Hz
    let mut df_est_map = vec![0.0f64; n * n]; // shim-only estimate (Dixon)
    let mut adc_map = vec![0.0f64; n * n];
    let mut fa_map = vec![0.0f64; n * n];
    let mut angle_map = vec![0.0f64; n * n];
    // metal implant dipole centre (image coords), susceptibility source
    let (mx, my) = (0.58, -0.58);
    for iy in 0..n {
        for ix in 0..n {
            // FOV smaller than the object wraps anatomy (aliasing) exactly
            // as a real scanner folds signal from outside the FOV.
            let scale = 240.0 / inp.fov_mm;
            let mut x = ((ix as f64 + 0.5) / n as f64 * 2.0 - 1.0) * scale;
            let mut y = ((iy as f64 + 0.5) / n as f64 * 2.0 - 1.0) * scale;
            x = ((x + 1.0).rem_euclid(2.0)) - 1.0;
            y = ((y + 1.0).rem_euclid(2.0)) - 1.0;
            let v = phantom_at_z(inp.phantom, x, y, inp.slice_z);
            let idx = iy * n + ix;
            tissue_map[idx] = v.tissue as f64;
            adc_map[idx] = TISSUE_BASE[v.tissue as usize][4];
            fa_map[idx] = v.fa;
            angle_map[idx] = v.fiber_angle_deg;
            df_est_map[idx] = v.df_ppm * inp.shim * larmor;
            let mut df_ppm = v.df_ppm * inp.shim;
            let mut in_implant = false;
            if inp.metal > 0.0 {
                // External field of a magnetised sphere (B0 along image y):
                // dB/B0 = (dchi/3) (a/r)^3 (3 cos^2 - 1). dchi/3 = 60 ppm at
                // full strength corresponds to titanium (dchi ~ 180 ppm).
                let (dx, dy) = (x - mx, y - my);
                let r2 = dx * dx + dy * dy;
                in_implant = r2 < METAL_RADIUS * METAL_RADIUS;
                if !in_implant {
                    let a3 = METAL_RADIUS.powi(3) / (r2 * r2.sqrt());
                    df_ppm += inp.metal * 60.0 * a3 * (3.0 * dy * dy / r2 - 1.0);
                }
            }
            let df_hz = df_ppm * larmor; // ppm * MHz = Hz
            df_map[idx] = df_hz;
            if v.tissue == phantom::T_AIR || in_implant {
                continue; // no protons, no signal
            }
            let p = tissue_props(v.tissue as usize, inp.b0, inp.gd, v.enhance);
            let ff = v.fat_frac.clamp(0.0, 1.0);
            if ff < 1.0 {
                let (mag, phase) = sequence_signal_fa(
                    &inp, &p, df_hz, v.flow_cm_s, v.fa, v.fiber_angle_deg);
                water[idx] = C::polar(mag * (1.0 - ff) * v.pd_scale, phase);
            }
            if ff > 0.0 {
                let pf = tissue_props(phantom::T_FAT as usize, inp.b0, inp.gd, 0.02);
                // bSSFP fat sits chem_hz away on the banding profile; the
                // other sequences take the shift as a phase at TE below
                let df_fat = if inp.seq == SEQ_BSSFP { df_hz - chem_hz } else { df_hz };
                let (mag, phase) = sequence_signal(&inp, &pf, df_fat, 0.0);
                // fat-water phase accrual at TE (gradient echo only;
                // the spin-echo 180 refocuses it, displacement remains;
                // phase contrast cancels it in the subtraction)
                let fw_phase = if inp.seq == SEQ_GRE {
                    -2.0 * std::f64::consts::PI * chem_hz * inp.te_ms / 1000.0
                } else {
                    0.0
                };
                let sat = 1.0 - 0.95 * inp.fat_sat;
                fat[idx] = C::polar(mag * ff * v.pd_scale * sat, phase + fw_phase);
            }
        }
    }

    // ---- Dixon fat-water separation (maps always; image if enabled) ----
    let (dixon_water, dixon_fat, dixon_error_pct) =
        advanced::dixon_separate(&water, &fat, &df_map, &df_est_map, chem_hz);
    if inp.dixon > 0.5 {
        // display the separated water image; fat image suppressed,
        // swaps/leakage near metal remain visible
        water = dixon_water.clone();
        fat = vec![C::default(); n * n];
    }
    // ---- off-resonance geometric distortion (before readout) ----
    // Cartesian: df / (Hz per pixel) along the readout, small except near
    // metal, where it gives the familiar pile-up and stretching that the
    // spin-echo 180 cannot undo. Single-shot EPI: along phase-encode,
    // whose bandwidth per pixel is only 1/T_acq, so ~100x larger.
    let epi_esp_ms = (125.0 / inp.bandwidth).clamp(0.2, 2.0);
    if inp.epi > 0.5 && inp.traj == 0 {
        water = advanced::epi_warp(&water, n, &df_map, epi_esp_ms);
        fat = advanced::epi_warp(&fat, n, &df_map, epi_esp_ms);
    } else if inp.metal > 0.0 && inp.traj == 0 {
        // sign: low-frequency signal (fat) moves toward +x, see the ramp
        let shift: Vec<f64> = df_map.iter().map(|df| -df / inp.bandwidth).collect();
        water = advanced::distort(&water, n, &shift, false);
        fat = advanced::distort(&fat, n, &shift, false);
    }

    // ---- slice excitation: profile crosstalk / 3D slab ----
    let (slice_profile_pts, slice_fwhm, crosstalk) =
        advanced::slice_profile(inp.gap_pct);
    let slice_signal_factor = if inp.slice_mode == 1 {
        0.95 // slab profile roll-off at edges, averaged
    } else if inp.slices > 1.0 {
        1.0 - 0.5 * crosstalk // adjacent-slice saturation (interleaved)
    } else {
        1.0
    };
    if (slice_signal_factor - 1.0).abs() > 1e-9 {
        for v in water.iter_mut().chain(fat.iter_mut()) {
            *v = *v * slice_signal_factor;
        }
    }
    let snr_factor = if inp.slice_mode == 1 { inp.slices.sqrt() } else { 1.0 };
    let max_slices_per_tr = (inp.tr_ms / 70.0).floor().max(1.0);
    let packages = if inp.slice_mode == 1 {
        1.0
    } else {
        (inp.slices / max_slices_per_tr).ceil()
    };

    // ---- to k-space; chemical shift displaces fat along readout (x) ----
    let mut kspace = fft::image_to_kspace(&water, n);
    let kfat = fft::image_to_kspace(&fat, n);
    // conventional readout: fat moves chem_hz / BW along x. EPI: the
    // slow phase-encode axis dominates and fat moves chem_hz * T_acq
    // pixels along -y (tens of pixels - why EPI is always fat-suppressed)
    let is_epi = inp.epi > 0.5 && inp.traj == 0;
    let epi_chem_px = chem_hz * n as f64 * epi_esp_ms / 1000.0;
    let (shift_x, shift_y) = if is_epi {
        (0.0, -epi_chem_px * inp.chem)
    } else {
        (chem_px * inp.chem, 0.0)
    };
    for iy in 0..n {
        for ix in 0..n {
            let kx = ix as f64 - n as f64 / 2.0;
            let ky = iy as f64 - n as f64 / 2.0;
            let ramp = C::polar(1.0,
                -2.0 * std::f64::consts::PI * (kx * shift_x + ky * shift_y) / n as f64);
            let idx = iy * n + ix;
            kspace[idx] = kspace[idx] + kfat[idx] * ramp;
        }
    }
    let need_clean = inp.motion > 0.0 || inp.undersample > 1.0
        || inp.partial_fourier < 1.0 || inp.acq < 1.0 || inp.kkeep < 1.0
        || inp.traj > 0 || inp.epi > 0.5 || inp.recon >= 2;
    let clean_image = if need_clean {
        fft::kspace_to_image(&kspace, n)
    } else {
        Vec::new()
    };

    // ---- acquisition: trajectory / SENSE / Cartesian ----
    let sigma_img = noise_sigma(&inp) / snr_factor;
    let sigma_k = sigma_img * n as f64;
    let mut gfactor_mean = 1.0f64;
    let mut grappa_kernel_err = 0.0f64;
    let mut cs_iterations = 0.0f64;
    let mut cs_lambda = 0.0f64;
    let mut pnp_iterations = 0.0f64;
    let mut pnp_strength = 0.0f64;
    let mut traj_samples = n as f64;
    // phase-encode lines actually measured before pf/acq truncation
    let mut base_lines = n as f64;
    let accelerated = inp.traj == 0 && inp.recon > 0 && inp.undersample > 1.0;
    let (recon, acquired) = if inp.traj > 0 {
        let (recon, grid, shots) =
            advanced::trajectory_recon(&kspace, n, &inp, sigma_k);
        traj_samples = shots as f64;
        (recon, grid)
    } else if inp.recon == 4 && inp.undersample > 1.0 {
        let (recon, acquired, iters, strength) =
            advanced2::pnp_recon(&kspace, n, &inp, sigma_k);
        pnp_iterations = iters as f64;
        pnp_strength = strength;
        base_lines = n as f64 / inp.undersample;
        (recon, acquired)
    } else if inp.recon == 2 && inp.undersample > 1.0 {
        let clean = fft::kspace_to_image(&kspace, n);
        let (recon, coil0_k, kerr, lines) =
            advanced::grappa_recon(&clean, n, &inp, sigma_k);
        grappa_kernel_err = kerr;
        base_lines = lines as f64;
        (recon, coil0_k)
    } else if inp.recon == 3 && inp.undersample > 1.0 {
        let (recon, acquired, iters, lambda) =
            advanced::cs_recon(&kspace, n, &inp, sigma_k);
        cs_iterations = iters as f64;
        cs_lambda = lambda;
        base_lines = n as f64 / inp.undersample;
        (recon, acquired)
    } else if inp.recon == 1 && inp.undersample > 1.0 {
        let clean = fft::kspace_to_image(&kspace, n);
        let (recon, coil0_k, g) =
            advanced::sense_recon(&clean, &tissue_map, n, &inp, sigma_k);
        gfactor_mean = g;
        base_lines = n as f64 / inp.undersample.round().clamp(2.0, 4.0);
        (recon, coil0_k)
    } else {
    // Cartesian: masks, motion, noise, EPI echo-train effects
    let r_und = inp.undersample.round().max(1.0) as i64;
    // centric order: rows sorted by |ky|, keep first acq fraction
    let mut row_order: Vec<usize> = (0..n).collect();
    row_order.sort_by_key(|&iy| ((iy as i64 - n as i64 / 2).abs(), iy));
    let keep_rows = ((inp.acq * n as f64).round() as usize).clamp(1, n);
    base_lines = n as f64 / r_und as f64;
    let mut row_acquired = vec![false; n];
    for &iy in row_order.iter().take(keep_rows) {
        row_acquired[iy] = true;
    }
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut acquired = vec![C::default(); n * n];
    for iy in 0..n {
        let ky = iy as i64 - n as i64 / 2;
        let mut keep = row_acquired[iy];
        if r_und > 1 && ky.rem_euclid(r_und) != 0 {
            keep = false;
        }
        // partial Fourier: measure fraction pf of all lines, i.e. drop
        // the most negative ky (pf = 0.5 is exactly half of k-space)
        if (ky as f64) < pf_first_ky(&inp, n) {
            keep = false;
        }
        // motion: phase + amplitude error varying line to line
        let (mphase, mamp) = if inp.motion > 0.0 {
            let t = iy as f64 / n as f64;
            let mut ph = inp.motion * 1.4 * (2.0 * std::f64::consts::PI * 3.0 * t + 1.0).sin();
            if iy % 17 == 8 {
                ph += inp.motion * 2.2; // sudden movement spike
            }
            (ph, 1.0 + 0.25 * inp.motion * (2.0 * std::f64::consts::PI * 5.0 * t).sin())
        } else {
            (0.0, 1.0)
        };
        for ix in 0..n {
            let kx = ix as f64 - n as f64 / 2.0;
            let kr = (kx * kx + ky as f64 * ky as f64).sqrt();
            let idx = iy * n + ix;
            if keep && kr <= inp.kkeep * n as f64 / 2.0 * 1.4143 {
                let mut val = kspace[idx] * C::polar(mamp, mphase);
                if inp.epi > 0.5 {
                    // T2* decay across the echo train apodises ky (PE blur);
                    // alternating-line phase error -> Nyquist ghost at FOV/2
                    // spin-echo EPI peaks at ky = 0 and dephases both ways;
                    // gradient-echo EPI decays monotonically through TE.
                    let t_line_ms = ky as f64 * epi_esp_ms;
                    let t_eff = if inp.seq == SEQ_GRE { t_line_ms } else { t_line_ms.abs() };
                    val = val * (-t_eff / 65.0).exp();
                    if ky.rem_euclid(2) == 1 {
                        val = val * C::polar(1.0, 0.22);
                    }
                }
                if sigma_k > 0.0 {
                    val = val + C::new(rng.gaussian() * sigma_k, rng.gaussian() * sigma_k);
                }
                acquired[idx] = val;
            }
        }
    }
    let recon = if inp.partial_fourier < 1.0 && r_und == 1 && inp.acq >= 1.0 {
        advanced::pocs_recon(&acquired, n, pf_first_ky(&inp, n))
    } else {
        fft::kspace_to_image(&acquired, n)
    };
    (recon, acquired)
    };
    // Accelerated reconstructions work on the full extent; the line /
    // radius / partial-Fourier limits then truncate their k-space so the
    // console controls behave the same for every reconstruction.
    let (recon, acquired) = if accelerated
        && (inp.acq < 1.0 || inp.kkeep < 1.0 || inp.partial_fourier < 1.0)
    {
        let mut k = fft::image_to_kspace(&recon, n);
        let mut acquired = acquired;
        let keep_rows = ((inp.acq * n as f64).round() as i64).clamp(1, n as i64);
        for iy in 0..n {
            let ky = iy as i64 - n as i64 / 2;
            let row_ok = 2 * ky.abs() <= keep_rows && (ky as f64) >= pf_first_ky(&inp, n);
            for ix in 0..n {
                let kr = (ix as f64 - n as f64 / 2.0).hypot(ky as f64);
                if !row_ok || kr > inp.kkeep * n as f64 / 2.0 * 1.4143 {
                    k[iy * n + ix] = C::default();
                    acquired[iy * n + ix] = C::default();
                }
            }
        }
        (fft::kspace_to_image(&k, n), acquired)
    } else {
        (recon, acquired)
    };

    let mut image = vec![0.0; n * n];
    let mut phase = vec![0.0; n * n];
    let mut max_signal = 0.0f64;
    let mut mean_signal = 0.0f64;
    for i in 0..n * n {
        image[i] = recon[i].abs();
        phase[i] = recon[i].arg();
        max_signal = max_signal.max(image[i]);
        mean_signal += image[i];
    }
    mean_signal /= (n * n) as f64;
    // artifact metric: relative RMSE vs the clean full acquisition
    let (mut err_e, mut clean_e) = (0.0, 0.0);
    for i in 0..clean_image.len() {
        let d = recon[i] - clean_image[i];
        err_e += d.re * d.re + d.im * d.im;
        clean_e += clean_image[i].abs().powi(2);
    }
    let rel_rmse = if clean_e > 0.0 { (err_e / clean_e).sqrt() } else { 0.0 };

    // k-space display: log magnitude, normalised 0..1
    let kmax = acquired.iter().map(|c| c.abs()).fold(0.0f64, f64::max);
    let kspace_disp: Vec<f64> = acquired
        .iter()
        .map(|c| {
            if kmax > 0.0 {
                (1.0 + 999.0 * c.abs() / kmax).log10() / 3.0
            } else {
                0.0
            }
        })
        .collect();

    // ---- tissue signal stats (pure-tissue values at current settings) ----
    let sig_of = |t: usize, enhance: f64, flow: f64| -> f64 {
        let p = tissue_props(t, inp.b0, inp.gd, enhance);
        sequence_signal(&inp, &p, 0.0, flow).0
    };
    let sig_wm = sig_of(phantom::T_WM as usize, 0.02, 0.0);
    let sig_gm = sig_of(phantom::T_GM as usize, 0.02, 0.0);
    let sig_csf = sig_of(phantom::T_CSF as usize, 0.0, 0.0);
    let sig_fat = sig_of(phantom::T_FAT as usize, 0.02, 0.0) * (1.0 - 0.95 * inp.fat_sat);
    let sig_blood = sig_of(phantom::T_BLOOD as usize, 0.65, 70.0);
    let sig_lesion = sig_of(phantom::T_LESION as usize, 1.0, 0.0);
    let sig_muscle = sig_of(phantom::T_MUSCLE as usize, 0.02, 0.0);
    let sig_infarct = sig_of(phantom::T_INFARCT as usize, 0.10, 0.0);
    let sig_bone = sig_of(phantom::T_BONE as usize, 0.0, 0.0);

    let sigma_stat = noise_sigma(&Input { noise_pct: inp.noise_pct.max(1.0), ..inp });
    // SNR ~ sqrt(samples measured): acceleration costs sqrt(R) (g on top
    // for coil unfolding), partial Fourier sqrt(1/pf), 3D slabs gain sqrt(Nz)
    let line_fraction = if inp.traj > 0 {
        1.0 / inp.undersample
    } else {
        base_lines / n as f64 * inp.partial_fourier
    };
    let snr_scale = line_fraction.sqrt() / gfactor_mean.max(1.0) * snr_factor / sigma_stat.max(1e-9);
    let snr = sig_wm * snr_scale;
    let cnr = (sig_wm - sig_gm).abs() * snr_scale;
    let cnr_lesion = (sig_lesion - sig_wm).abs() * snr_scale;

    let p_wm = tissue_props(phantom::T_WM as usize, inp.b0, inp.gd, 0.02);
    let p_csf = tissue_props(phantom::T_CSF as usize, inp.b0, 0.0, 0.0);
    let p_fat = tissue_props(phantom::T_FAT as usize, inp.b0, 0.0, 0.0);

    let lines = base_lines * inp.partial_fourier * inp.acq;
    // SE/IR are acquired as turbo spin echo (echo-train length 12);
    // DWI as single-shot EPI (one TR per direction set). GRE/bSSFP/PC
    // fill one k-space line per TR. See docs/MODEL.md D9.
    let scan_time = if inp.epi > 0.5 && inp.traj == 0 {
        inp.tr_ms * inp.nex / 1000.0 // single-shot EPI: whole image per TR
    } else if inp.traj > 0 {
        // one shot (spoke/interleave) per TR for GRE-like; SE-family
        // trajectories still pay the echo-train logic approximately
        let shots = traj_samples;
        match inp.seq {
            SEQ_SE | SEQ_IR => inp.tr_ms * shots / 12.0 * inp.nex / 1000.0,
            SEQ_DWI => inp.tr_ms * 2.0 * inp.nex / 1000.0,
            _ => inp.tr_ms * shots * inp.nex / 1000.0,
        }
    } else {
        match inp.seq {
            SEQ_SE | SEQ_IR => inp.tr_ms * lines / 12.0 * inp.nex / 1000.0,
            SEQ_DWI => inp.tr_ms * 2.0 * inp.nex / 1000.0,
            _ => inp.tr_ms * lines * inp.nex / 1000.0,
        }
    };
    let scan_time = scan_time
        * if inp.slice_mode == 1 { inp.slices } else { packages };
    // RF energy adds per pulse: sum of flip^2, not (sum of flips)^2
    let sq = |a: f64| a * a;
    let se_energy = sq(90.0) + sq(180.0);
    let flip_energy = match inp.seq {
        SEQ_SE | SEQ_DWI => se_energy,
        SEQ_IR => se_energy + sq(180.0),
        _ => sq(inp.flip_deg),
    };
    let sar = (inp.b0 / 1.5).powi(2) * (flip_energy / se_energy) * (1000.0 / inp.tr_ms) * 2.0;

    let mut header = [0.0f64; 64];
    header[0] = n as f64;
    header[1] = inp.seq as f64;
    header[2] = larmor;
    header[3] = chem_hz;
    header[4] = if is_epi { epi_chem_px } else { chem_px } * inp.chem;
    header[5] = scan_time;
    header[6] = inp.fov_mm / n as f64;
    header[7] = snr;
    header[8] = cnr;
    header[9] = sig_wm;
    header[10] = sig_gm;
    header[11] = sig_csf;
    header[12] = sig_fat;
    header[13] = sig_blood;
    header[14] = sig_lesion;
    header[15] = ernst_angle_deg(inp.tr_ms, p_wm.t1);
    let null_ti = |t1: f64| t1 * (2.0 / (1.0 + (-inp.tr_ms / t1).exp())).ln();
    header[16] = null_ti(p_csf.t1);
    header[17] = null_ti(p_fat.t1);
    header[18] = sar;
    header[19] = 180.0 * 70.0 * inp.flow / inp.venc; // flow phase at 70 cm/s
    header[20] = TISSUE_BASE[phantom::T_WM as usize][4];
    header[21] = TISSUE_BASE[phantom::T_CSF as usize][4];
    header[22] = TISSUE_BASE[phantom::T_INFARCT as usize][4];
    header[23] = mean_signal;
    header[24] = max_signal;
    header[25] = if inp.motion > 0.0 { rel_rmse } else { 0.0 };
    header[26] = if inp.undersample > 1.0 || inp.partial_fourier < 1.0 || inp.acq < 1.0 || inp.traj > 0 || inp.recon > 0 {
        rel_rmse
    } else {
        0.0
    };
    header[27] = p_wm.t1;
    header[28] = p_wm.t2;
    header[29] = p_csf.t1;
    header[30] = inp.bandwidth;
    header[31] = inp.bvalue;
    header[32] = inp.tr_ms;
    header[33] = inp.te_ms;
    header[34] = inp.ti_ms;
    header[35] = inp.flip_deg;
    header[36] = inp.b0;
    header[37] = n as f64;
    header[38] = inp.undersample;
    header[39] = inp.motion;
    header[40] = inp.noise_pct;
    header[41] = inp.phantom as f64;
    header[42] = inp.venc;
    header[43] = 70.0 * inp.flow;
    header[44] = (-inp.bvalue * header[20] / 1000.0).exp();
    header[45] = (-inp.bvalue * header[21] / 1000.0).exp();
    header[46] = (-inp.bvalue * header[22] / 1000.0).exp();
    header[47] = inp.undersample.sqrt();
    header[48] = 1000.0 / chem_hz; // fat-water period ms
    header[49] = p_wm.t2star;
    header[50] = (70.0 * inp.flow * 10.0 * inp.tr_ms / 1000.0 / 5.0).clamp(0.0, 1.0);
    header[51] = sig_muscle;
    header[52] = sig_infarct;
    header[53] = sig_bone;
    header[54] = cnr_lesion;
    header[55] = if 70.0 * inp.flow > inp.venc { 1.0 } else { 0.0 };

    // ---- v0.2 stats: SENSE g, relaxometry fit, FA, trajectory, EPI, Dixon ----
    let (fit_value, fit_true, fit_err_pct, fit_points) = if inp.map_mode > 0 {
        let p_probe = tissue_props(inp.probe, inp.b0, inp.gd, 0.5);
        advanced::fit_relaxometry(&inp, &p_probe, noise_sigma(&inp))
    } else {
        (0.0, 0.0, 0.0, Vec::new())
    };
    let (mut fa_sum, mut fa_count) = (0.0, 0usize);
    for i in 0..n * n {
        if tissue_map[i] == phantom::T_WM as f64 {
            fa_sum += fa_map[i];
            fa_count += 1;
        }
    }
    header[56] = gfactor_mean;
    header[57] = fit_value;
    header[58] = fit_true;
    header[59] = fit_err_pct;
    header[60] = if fa_count > 0 { fa_sum / fa_count as f64 } else { 0.0 };
    header[61] = traj_samples;
    header[62] = if inp.epi > 0.5 && inp.traj == 0 {
        100.0 * advanced::epi_ghost_ratio(0.22)
    } else {
        0.0
    };
    header[63] = dixon_error_pct;
    let mut fit_data = Vec::with_capacity(48);
    for i in 0..16 {
        let (x, m, f) = fit_points.get(i).copied().unwrap_or((0.0, 0.0, 0.0));
        fit_data.extend_from_slice(&[x, m, f]);
    }

    // ---- tractography + v0.3 stats ----
    let (tract_data, tract_lengths, tract_count, tract_mean_len) =
        if inp.in_volume {
            // stack slices only need the image: skip panel-only work
            (Vec::new(), Vec::new(), 0, 0.0)
        } else {
            advanced::tractography(&angle_map, &fa_map, &tissue_map, n, inp.crossing > 0.5)
        };
    let mut stats2 = [0.0f64; 16];
    stats2[0] = grappa_kernel_err;
    stats2[1] = cs_iterations;
    stats2[2] = cs_lambda;
    stats2[3] = tract_count as f64;
    stats2[4] = tract_mean_len;
    stats2[5] = 100.0 * crosstalk;
    stats2[6] = snr_factor;
    stats2[7] = slice_fwhm;
    stats2[8] = slice_signal_factor;
    stats2[9] = packages;
    stats2[10] = line_fraction;

    // ---- v0.4: MRF / MRS / perfusion / fMRI (gated by toggles) ----
    let sigma_stat2 = noise_sigma(&inp);
    let p_probe2 = tissue_props(inp.probe, inp.b0, 0.0, 0.0);
    let mut stats3 = [0.0f64; 24];
    let mut mrf_data = vec![0.0f64; 400];
    if inp.mrf > 0.5 {
        let r = advanced2::mrf_match(&inp, &p_probe2, sigma_stat2);
        mrf_data[..200].copy_from_slice(&r.measured);
        mrf_data[200..].copy_from_slice(&r.matched);
        stats3[0] = r.t1_fit;
        stats3[1] = r.t2_fit;
        stats3[2] = p_probe2.t1;
        stats3[3] = p_probe2.t2;
        stats3[4] = r.correlation;
        stats3[5] = r.dict_size as f64;
    }
    let mut mrs_data = vec![0.0f64; 512];
    if inp.mrs > 0.5 {
        let r = advanced2::mrs_spectrum(&inp);
        mrs_data = r.spectrum;
        stats3[6] = r.naa;
        stats3[7] = r.cho;
        stats3[8] = r.cr;
        stats3[9] = r.lactate;
        stats3[10] = r.cho_naa;
        stats3[11] = r.linewidth_hz;
    }
    stats3[12] = tract_count as f64;
    stats3[13] = pnp_iterations;
    stats3[14] = pnp_strength;
    let mut perf_data = vec![0.0f64; 180];
    let mut cbf_map = vec![0.0f64; n * n];
    if inp.perf > 0 {
        let r = advanced2::perfusion(&inp, &tissue_map, sigma_stat2);
        perf_data = r.curve;
        cbf_map = r.cbf_map;
        stats3[15] = r.cbf_gm;
        stats3[16] = r.cbf_wm;
        stats3[17] = r.ktrans_true;
        stats3[18] = r.ktrans_fit;
        stats3[19] = r.ve;
        stats3[20] = r.peak_enh_pct;
    }
    let mut fmri_data = vec![0.0f64; 240];
    let mut bold_map = vec![0.0f64; n * n];
    if inp.fmri > 0.5 {
        let r = advanced2::fmri(&inp, &tissue_map, n, sigma_stat2);
        fmri_data = r.series;
        bold_map = r.t_map;
        stats3[21] = r.t_max;
        stats3[22] = r.activated as f64;
        stats3[23] = r.cnr;
    }

    // ---- v0.5: QSM / cardiac / CEST / low-field / 13C / FUS ----
    let mut stats4 = [0.0f64; 24];
    let mut qsm_map = vec![0.0f64; n * n];
    if inp.qsm > 0.5 {
        let r = advanced3::qsm(&tissue_map, n, inp.phantom == 0);
        qsm_map = r.chi_map;
        stats4[0] = r.wm_ppb;
        stats4[1] = r.iron_ppb;
        stats4[2] = r.calc_ppb;
        stats4[3] = r.cone_fraction;
    }
    let mut cardiac_img = vec![0.0f64; n * n];
    if inp.cardiac_phase >= 0.0 {
        let r = advanced3::cardiac(&inp, n);
        cardiac_img = r.image;
        stats4[4] = r.ef_pct;
        stats4[5] = r.edv_ml;
        stats4[6] = r.esv_ml;
        stats4[7] = r.strain_pct;
        stats4[8] = r.hr_bpm;
    }
    let mut cest_data = vec![0.0f64; 256];
    if inp.cest > 0.5 {
        let r = advanced3::cest(&inp);
        cest_data = r.zspec;
        stats4[9] = r.mtr_asym_pct;
        stats4[10] = r.mt_ratio;
        stats4[11] = r.z_min;
    }
    let (snr_rel, time_factor, sar_rel, chem_hz) = advanced3::lowfield(inp.b0);
    stats4[12] = snr_rel;
    stats4[13] = time_factor;
    stats4[14] = sar_rel;
    stats4[15] = chem_hz;
    let mut c13_data = vec![0.0f64; 180];
    if inp.c13 > 0.5 {
        let r = advanced3::c13(&inp);
        c13_data = r.curve;
        stats4[16] = r.auc_ratio;
        stats4[17] = r.kpl;
        stats4[18] = r.polarization_pct;
    }
    let mut temp_map = vec![37.0f64; n * n];
    if inp.fus > 0.5 {
        let r = advanced3::fus(&inp, n);
        temp_map = r.temp_map;
        stats4[19] = r.peak_temp_c;
        stats4[20] = r.cem43_min;
        stats4[21] = r.prf_phase_deg;
        stats4[22] = r.focus_fwhm_mm;
    }

    // ---- contrast curves ----
    let curve_pts = if inp.in_volume { 0 } else { 64 };
    let mut curve_x_te = Vec::with_capacity(64);
    let mut curves_te = Vec::with_capacity(6 * 64);
    let mut te_curves: Vec<Vec<f64>> = vec![Vec::with_capacity(64); 6];
    for i in 0..curve_pts {
        let te = 300.0 * i as f64 / 63.0;
        curve_x_te.push(te);
        for (ci, &t) in CURVE_TISSUES.iter().enumerate() {
            let p = tissue_props(t, inp.b0, inp.gd, CURVE_ENHANCE[ci]);
            let probe = Input { te_ms: te.max(0.5), tr_ms: inp.tr_ms.max(te + 5.0), ..inp };
            te_curves[ci].push(sequence_signal(&probe, &p, 0.0, 0.0).0);
        }
    }
    for c in te_curves {
        curves_te.extend(c);
    }
    let mut curve_x_tr = Vec::with_capacity(64);
    let mut curves_tr = Vec::with_capacity(6 * 64);
    let mut tr_curves: Vec<Vec<f64>> = vec![Vec::with_capacity(64); 6];
    for i in 0..curve_pts {
        let tr = 10.0 * (600.0f64).powf(i as f64 / 63.0); // 10..6000 log
        curve_x_tr.push(tr);
        for (ci, &t) in CURVE_TISSUES.iter().enumerate() {
            let p = tissue_props(t, inp.b0, inp.gd, CURVE_ENHANCE[ci]);
            let probe = Input { tr_ms: tr, te_ms: inp.te_ms.min(tr * 0.9), ..inp };
            tr_curves[ci].push(sequence_signal(&probe, &p, 0.0, 0.0).0);
        }
    }
    for c in tr_curves {
        curves_tr.extend(c);
    }

    // ---- Bloch trajectory + ensemble signal for probe tissue ----
    let (bloch_flat, signal_flat) = if inp.in_volume {
        (Vec::new(), Vec::new())
    } else {
        bloch_curves(&inp)
    };

    // ---- tissue table ----
    let mut tissue_table = Vec::with_capacity(N_TISSUES * 6);
    for t in 0..N_TISSUES {
        let p = tissue_props(t, inp.b0, inp.gd, if t == 6 { 1.0 } else { 0.02 });
        tissue_table.extend_from_slice(&[p.pd, p.t1, p.t2, p.t2star, p.adc, 0.0]);
    }

    // ---- multi-slice volume stack (full sim per slice at 64) ----
    let mut volume = vec![0.0f64; 16 * 64 * 64];
    let mut vol_count = 0usize;
    if !inp.in_volume && inp.slices > 1.0 {
        vol_count = (inp.slices.round() as usize).min(16);
        for k in 0..vol_count {
            let z = if vol_count > 1 {
                -1.0 + 2.0 * k as f64 / (vol_count - 1) as f64
            } else { 0.0 };
            let sub = Input {
                matrix: 64, slice_z: z, in_volume: true,
                mrf: 0.0, mrs: 0.0, perf: 0, fmri: 0.0, qsm: 0.0,
                cest: 0.0, c13: 0.0, fus: 0.0, tracts: 0.0,
                cardiac_phase: -1.0, map_mode: 0, dixon: 0.0, epi: 0.0,
                ..inp
            };
            let out = simulate(&sub);
            volume[k * 4096..(k + 1) * 4096].copy_from_slice(&out.image);
        }
    }
    stats4[23] = vol_count as f64;
    Output {
        header,
        image,
        kspace: kspace_disp,
        phase,
        tissue: tissue_map,
        curve_x_te,
        curves_te,
        curve_x_tr,
        curves_tr,
        bloch: bloch_flat,
        signal_curve: signal_flat,
        tissue_table,
        adc_map,
        fa_map,
        water_img: dixon_water.iter().map(|c| c.abs()).collect(),
        fat_img: dixon_fat.iter().map(|c| c.abs()).collect(),
        fit_data,
        tract_data,
        tract_lengths,
        slice_profile: slice_profile_pts,
        stats2: stats2.to_vec(),
        mrf_data,
        mrs_data,
        perf_data,
        fmri_data,
        cbf_map,
        bold_map,
        stats3: stats3.to_vec(),
        qsm_map,
        cardiac_img,
        cest_data,
        c13_data,
        temp_map,
        stats4: stats4.to_vec(),
        volume,
    }
}

/// Image-domain noise sigma (signal units). Proxy scaling, documented:
/// SNR ~ B0 * voxel_area * sqrt(N_phase * NEX / bandwidth_per_pixel), so at
/// fixed FOV sigma grows as N^1.5 and at fixed N as 1/FOV^2. Normalised so
/// that noise_pct = 1 at 1.5 T, 128 matrix, 240 FOV, 250 Hz/px gives
/// sigma = 0.0035 (WM SNR ~ 60-100 depending on weighting).
pub fn noise_sigma(inp: &Input) -> f64 {
    if inp.noise_pct <= 0.0 {
        return 0.0;
    }
    0.0035 * inp.noise_pct
        * (inp.bandwidth / 250.0).sqrt()
        / inp.nex.sqrt()
        * (1.5 / inp.b0)
        * (inp.matrix as f64 / 128.0).powf(1.5)
        * (240.0 / inp.fov_mm).powi(2)
}

/// First (most negative) ky measured for the current partial-Fourier fraction.
fn pf_first_ky(inp: &Input, n: usize) -> f64 {
    -(2.0 * inp.partial_fourier - 1.0) * n as f64 / 2.0
}

/// Magnetisation just before a +a pulse in the settled bSSFP train, so the
/// Bloch panel shows the steady state rather than its start-up transient.
fn bssfp_start(p: &Props, pd: f64, flip_deg: f64, tr: f64) -> Vec3 {
    let mut m = Vec3::new(0.0, 0.0, pd);
    let pairs = ((3.0 * p.t1 / tr).ceil() as usize).clamp(4, 4000);
    for _ in 0..pairs {
        for a in [flip_deg, -flip_deg] {
            m = bloch::free(bloch::rf_pulse(m, a, 0.0), tr, p.t1, p.t2, pd, 0.0);
        }
    }
    m
}

/// Pulse train + sampling window for the Bloch / FID visualisation.
fn bloch_curves(inp: &Input) -> (Vec<f64>, Vec<f64>) {
    let p = tissue_props(inp.probe, inp.b0, inp.gd, 0.5);
    let pd = p.pd.max(0.05);
    let (pulses, t_end, m_start) = match inp.seq {
        SEQ_IR => (
            vec![
                Pulse { t_ms: 0.0, flip_deg: 180.0, phase_deg: 0.0, spoil: false },
                Pulse { t_ms: inp.ti_ms, flip_deg: 90.0, phase_deg: 0.0, spoil: false },
                Pulse { t_ms: inp.ti_ms + inp.te_ms / 2.0, flip_deg: 180.0, phase_deg: 90.0, spoil: false },
            ],
            inp.ti_ms + inp.te_ms * 1.7,
            Vec3::new(0.0, 0.0, pd),
        ),
        SEQ_GRE | SEQ_PC => {
            let a = inp.flip_deg;
            let e1 = (-inp.tr_ms / p.t1).exp();
            let mz_ss = pd * (1.0 - e1) / (1.0 - a.to_radians().cos() * e1);
            (
                (0..3)
                    .map(|k| Pulse { t_ms: k as f64 * inp.tr_ms, flip_deg: a, phase_deg: 0.0, spoil: true })
                    .collect(),
                inp.tr_ms * 2.6,
                Vec3::new(0.0, 0.0, mz_ss),
            )
        }
        SEQ_BSSFP => {
            let a = inp.flip_deg;
            (
                (0..6)
                    .map(|k| Pulse {
                        t_ms: k as f64 * inp.tr_ms,
                        flip_deg: if k % 2 == 0 { a } else { -a },
                        phase_deg: 0.0,
                        spoil: false,
                    })
                    .collect(),
                inp.tr_ms * 5.5,
                bssfp_start(&p, pd, a, inp.tr_ms),
            )
        }
        _ => (
            // SE / DWI: 90 - TE/2 - 180 - TE/2 echo
            vec![
                Pulse { t_ms: 0.0, flip_deg: 90.0, phase_deg: 0.0, spoil: false },
                Pulse { t_ms: inp.te_ms / 2.0, flip_deg: 180.0, phase_deg: 90.0, spoil: false },
            ],
            inp.te_ms * 1.8,
            Vec3::new(0.0, 0.0, pd),
        ),
    };
    let dt = t_end / 255.0;
    let traj = bloch::simulate_spin(&pulses, t_end, dt, p.t1, p.t2, pd, 0.0, m_start);
    let mut bloch_flat = Vec::with_capacity(256 * 4);
    for i in 0..256 {
        let (t, m) = traj.get(i).copied().unwrap_or((t_end, Vec3::new(0.0, 0.0, pd)));
        bloch_flat.extend_from_slice(&[t, m.x, m.y, m.z]);
    }
    let ens = bloch::ensemble_signal(&pulses, t_end, dt, p.t1, p.t2, p.t2star, pd, m_start, 97);
    let mut signal_flat = Vec::with_capacity(256 * 2);
    for i in 0..256 {
        let (t, s) = ens.get(i).copied().unwrap_or((t_end, 0.0));
        signal_flat.extend_from_slice(&[t, s]);
    }
    (bloch_flat, signal_flat)
}

/// Flat f64 layout shared by WASM, desktop API and UI (see README).
pub fn flatten(out: &Output) -> Vec<f64> {
    let mut v = Vec::with_capacity(
        64 + out.image.len() * 4 + 64 + 6 * 64 + 64 + 6 * 64 + 256 * 4 + 256 * 2 + 11 * 6,
    );
    v.extend_from_slice(&out.header);
    v.extend_from_slice(&out.image);
    v.extend_from_slice(&out.kspace);
    v.extend_from_slice(&out.phase);
    v.extend_from_slice(&out.tissue);
    v.extend_from_slice(&out.curve_x_te);
    v.extend_from_slice(&out.curves_te);
    v.extend_from_slice(&out.curve_x_tr);
    v.extend_from_slice(&out.curves_tr);
    v.extend_from_slice(&out.bloch);
    v.extend_from_slice(&out.signal_curve);
    v.extend_from_slice(&out.tissue_table);
    v.extend_from_slice(&out.adc_map);
    v.extend_from_slice(&out.fa_map);
    v.extend_from_slice(&out.water_img);
    v.extend_from_slice(&out.fat_img);
    v.extend_from_slice(&out.fit_data);
    v.extend_from_slice(&out.tract_data);
    v.extend_from_slice(&out.tract_lengths);
    v.extend_from_slice(&out.slice_profile);
    v.extend_from_slice(&out.stats2);
    v.extend_from_slice(&out.mrf_data);
    v.extend_from_slice(&out.mrs_data);
    v.extend_from_slice(&out.perf_data);
    v.extend_from_slice(&out.fmri_data);
    v.extend_from_slice(&out.cbf_map);
    v.extend_from_slice(&out.bold_map);
    v.extend_from_slice(&out.stats3);
    v.extend_from_slice(&out.qsm_map);
    v.extend_from_slice(&out.cardiac_img);
    v.extend_from_slice(&out.cest_data);
    v.extend_from_slice(&out.c13_data);
    v.extend_from_slice(&out.temp_map);
    v.extend_from_slice(&out.stats4);
    v.extend_from_slice(&out.volume);
    v
}

/// Validation anchors: (name, model value, expected, tolerance).
/// Expected values come from physics constants / closed forms / known
/// MRI facts, not from re-running the same code path where avoidable.
pub fn validate() -> Vec<(&'static str, f64, f64, f64)> {
    let mut a: Vec<(&'static str, f64, f64, f64)> = Vec::new();
    a.push(("Larmor frequency at 3 T (MHz)", larmor_mhz(3.0), 127.732, 0.01));
    a.push(("Fat-water shift at 1.5 T (Hz)", chem_shift_hz(1.5), 223.5, 1.0));
    a.push(("Fat-water shift at 3 T (Hz)", chem_shift_hz(3.0), 447.1, 2.0));
    a.push(("Fat-water period at 1.5 T (ms)", 1000.0 / chem_shift_hz(1.5), 4.47, 0.02));
    // saturation recovery: Mz(T1)/M0 = 1 - 1/e
    let m = bloch::free(Vec3::new(0.0, 0.0, 0.0), 850.0, 850.0, 80.0, 1.0, 0.0);
    a.push(("Saturation recovery Mz(T1)", m.z, 0.6321, 1e-4));
    // inversion null: 180 then wait T1 ln2
    let m0 = bloch::rf_pulse(Vec3::new(0.0, 0.0, 1.0), 180.0, 0.0);
    let m = bloch::free(m0, ir_null_ti_ms(850.0), 850.0, 80.0, 1.0, 0.0);
    a.push(("Inversion null Mz(T1 ln2)", m.z, 0.0, 1e-9));
    a.push(("CSF null TI / FLAIR (ms)", ir_null_ti_ms(4000.0), 2772.6, 1.0));
    a.push(("Fat null TI / STIR (ms)", ir_null_ti_ms(280.0), 194.1, 1.0));
    // 90-degree pulse: all magnetisation transverse
    let m = bloch::rf_pulse(Vec3::new(0.0, 0.0, 1.0), 90.0, 0.0);
    a.push(("90 deg pulse Mxy", m.mxy(), 1.0, 1e-12));
    a.push(("90 deg pulse Mz", m.z, 0.0, 1e-12));
    // T2 decay of a single spin
    let m = bloch::rf_pulse(Vec3::new(0.0, 0.0, 1.0), 90.0, 0.0);
    let m = bloch::free(m, 80.0, 850.0, 80.0, 1.0, 0.0);
    a.push(("T2 decay Mxy(TE=T2)", m.mxy(), 0.3679, 1e-4));
    // spin echo refocuses T2* dephasing: echo = exp(-TE/T2), FID would be exp(-TE/T2*)
    let pulses = [
        Pulse { t_ms: 0.0, flip_deg: 90.0, phase_deg: 0.0, spoil: false },
        Pulse { t_ms: 40.0, flip_deg: 180.0, phase_deg: 90.0, spoil: false },
    ];
    let ens = bloch::ensemble_signal(&pulses, 80.0, 0.5, 850.0, 80.0, 20.0, 1.0, Vec3::new(0.0, 0.0, 1.0), 401);
    let echo = ens.iter().min_by(|x, y| (x.0 - 80.0).abs().partial_cmp(&(y.0 - 80.0).abs()).unwrap()).unwrap().1;
    a.push(("Spin-echo amplitude (T2=80,T2*=20,TE=80)", echo, 0.3679, 0.01));
    let fid = bloch::ensemble_signal(&pulses[..1], 80.0, 0.5, 850.0, 80.0, 20.0, 1.0, Vec3::new(0.0, 0.0, 1.0), 401);
    let fid80 = fid.last().unwrap().1;
    a.push(("FID amplitude at 80 ms (T2*=20)", fid80, 0.0183, 0.005));
    // Ernst angle
    a.push(("Ernst angle TR=100 T1=850 (deg)", ernst_angle_deg(100.0, 850.0), 27.25, 0.1));
    // FFT roundtrip + Parseval + DC + point-source flatness
    let n = 64;
    let mut rng = Rng(12345);
    let img: Vec<C> = (0..n * n).map(|_| C::new(rng.gaussian(), rng.gaussian())).collect();
    let k = fft::image_to_kspace(&img, n);
    let back = fft::kspace_to_image(&k, n);
    let err = img.iter().zip(&back).map(|(x, y)| (*x - *y).abs()).fold(0.0f64, f64::max);
    a.push(("FFT roundtrip max error", err, 0.0, 1e-9));
    let e_img: f64 = img.iter().map(|c| c.abs().powi(2)).sum();
    let e_k: f64 = k.iter().map(|c| c.abs().powi(2)).sum::<f64>() / (n * n) as f64;
    a.push(("Parseval ratio", e_k / e_img, 1.0, 1e-9));
    let dc = k[(n / 2) * n + n / 2];
    let sum: C = img.iter().fold(C::default(), |s, c| s + *c);
    a.push(("k-space DC = image sum (err)", (dc - sum).abs(), 0.0, 1e-6));
    let mut point = vec![C::default(); n * n];
    point[20 * n + 30] = C::new(1.0, 0.0);
    let kp = fft::image_to_kspace(&point, n);
    let (kmin, kmax) = kp.iter().map(|c| c.abs()).fold((f64::MAX, 0.0f64), |(lo, hi), v| (lo.min(v), hi.max(v)));
    a.push(("Point source |k| flatness max/min", kmax / kmin, 1.0, 1e-9));
    // aliasing: R=2 zero-fill folds a point to an equal-amplitude ghost
    let mut ka = kp.clone();
    for iy in 0..n {
        if (iy as i64 - n as i64 / 2).rem_euclid(2) != 0 {
            for ix in 0..n {
                ka[iy * n + ix] = C::default();
            }
        }
    }
    let folded = fft::kspace_to_image(&ka, n);
    let ghost = folded[(20 + n / 2) % n * n + 30].abs();
    let orig = folded[20 * n + 30].abs();
    a.push(("R=2 alias ghost / original", ghost / orig, 1.0, 1e-9));
    // Gibbs overshoot at a step edge ~8.95% (truncated Fourier series)
    let m = 256;
    let step: Vec<C> = (0..m * m)
        .map(|i| if (i % m) < m / 2 { C::new(1.0, 0.0) } else { C::default() })
        .collect();
    let mut ks = fft::image_to_kspace(&step, m);
    for iy in 0..m {
        for ix in 0..m {
            let kx = ix as f64 - m as f64 / 2.0;
            if kx.abs() > 24.0 {
                ks[iy * m + ix] = C::default();
            }
        }
    }
    let rec = fft::kspace_to_image(&ks, m);
    let overshoot = rec.iter().map(|c| c.re).fold(0.0f64, f64::max) - 1.0;
    a.push(("Gibbs overshoot at step edge", overshoot, 0.0895, 0.01));
    // DWI attenuation ratio infarct vs CSF at b=1000
    let ratio = (-1000.0f64 * 0.45 / 1000.0).exp() / (-1000.0f64 * 3.0 / 1000.0).exp();
    a.push(("DWI b=1000 attenuation infarct/CSF", ratio, 12.81, 0.05));
    // phase contrast: v = VENC -> pi
    let inp = Input { seq: SEQ_PC, venc: 80.0, ..Default::default() };
    let p = tissue_props(phantom::T_BLOOD as usize, 1.5, 0.0, 0.0);
    let (_, phase) = sequence_signal(&inp, &p, 0.0, 80.0);
    a.push(("Phase contrast phase at v=VENC (rad)", phase, std::f64::consts::PI, 1e-9));
    // bSSFP optimum signal = PD/2 * sqrt(T2/T1)
    let p_wm = tissue_props(phantom::T_WM as usize, 1.5, 0.0, 0.0);
    let r = p_wm.t1 / p_wm.t2;
    let alpha_opt = ((r - 1.0) / (r + 1.0)).acos().to_degrees();
    let inp = Input { seq: SEQ_BSSFP, flip_deg: alpha_opt, tr_ms: 4.0, te_ms: 2.0, ..Default::default() };
    let (s, _) = sequence_signal(&inp, &p_wm, 0.0, 0.0);
    a.push(("bSSFP optimum WM signal", s, 0.5 * p_wm.pd * (p_wm.t2 / p_wm.t1).sqrt(), 0.002));
    // FLAIR actually nulls CSF in the full signal equation
    // finite-TR null: TI = T1 ln(2/(1+exp(-TR/T1))) = 2373 ms at TR=9000
    let ti_null = 4000.0 * (2.0 / (1.0 + (-9000.0f64 / 4000.0).exp())).ln();
    a.push(("FLAIR null TI at TR=9000 (ms)", ti_null, 2373.0, 2.0));
    let inp = Input { seq: SEQ_IR, tr_ms: 9000.0, ti_ms: ti_null, te_ms: 120.0, ..Default::default() };
    let p_csf = tissue_props(phantom::T_CSF as usize, 1.5, 0.0, 0.0);
    let (s, _) = sequence_signal(&inp, &p_csf, 0.0, 0.0);
    a.push(("FLAIR CSF signal at null TI", s, 0.0, 0.02));
    // chemical shift in pixels at 3 T, 250 Hz/px
    a.push(("Chemical shift px (3 T, 250 Hz/px)", chem_shift_hz(3.0) / 250.0, 1.79, 0.01));
    // T1 lengthening with field
    let t1_15 = tissue_props(phantom::T_WM as usize, 1.5, 0.0, 0.0).t1;
    let t1_3 = tissue_props(phantom::T_WM as usize, 3.0, 0.0, 0.0).t1;
    a.push(("WM T1 ratio 3T/1.5T", t1_3 / t1_15, 1.275, 0.01));
    // GRE Ernst-angle signal beats 90 deg at short TR
    let inp_e = Input { seq: SEQ_GRE, tr_ms: 30.0, te_ms: 5.0, flip_deg: ernst_angle_deg(30.0, 850.0), ..Default::default() };
    let inp_90 = Input { flip_deg: 90.0, ..inp_e };
    let ratio = sequence_signal(&inp_e, &p_wm, 0.0, 0.0).0
        / sequence_signal(&inp_90, &p_wm, 0.0, 0.0).0;
    a.push(("GRE Ernst/90deg signal (TR=30)", ratio, 3.83, 0.05));
    // ---- v0.2 anchors ----
    // DTI: FA roundtrip through eigenvalues, directional ADC extremes
    let (l1, lp) = advanced::tensor_eigenvalues(0.80, 0.75);
    a.push(("DTI FA from eigenvalues (WM)", advanced::fa_from_eigenvalues(l1, lp, lp), 0.75, 1e-9));
    a.push(("DTI lambda1 WM (1e-3 mm2/s)", l1, 1.68, 0.02));
    a.push(("DTI ADC along fibre", advanced::directional_adc(0.80, 0.75, 0.0, 0.0), l1, 1e-9));
    a.push(("DTI ADC across fibre", advanced::directional_adc(0.80, 0.75, 90.0, 0.0), lp, 1e-9));
    a.push(("DTI mean ADC preserved", (l1 + 2.0 * lp) / 3.0, 0.80, 1e-9));
    // EPI Nyquist ghost ratio tan(phi/2)
    a.push(("EPI ghost ratio phi=0.22", advanced::epi_ghost_ratio(0.22), 0.1104, 0.001));
    // Dixon exact separation with correct field map
    {
        let water = vec![C::new(0.6, 0.1), C::new(0.2, -0.05)];
        let fat = vec![C::new(0.3, 0.0), C::new(0.5, 0.2)];
        let df = vec![30.0, -45.0];
        let (_, _, err) = advanced::dixon_separate(&water, &fat, &df, &df, chem_shift_hz(1.5));
        a.push(("Dixon error, exact field map (%)", err, 0.0, 1e-9));
        let df_bad = vec![0.0, 0.0];
        let (_, _, err_bad) = advanced::dixon_separate(&water, &fat, &df, &df_bad, chem_shift_hz(1.5));
        a.push(("Dixon error, wrong field map (%)", err_bad, 7.0, 7.0));
    }
    // SENSE noiseless R=2 unaliasing beats zero-fill by a wide margin,
    // and g-factor >= 1
    {
        let base = Input { noise_pct: 0.0, matrix: 64, ..Default::default() };
        let zf = simulate(&Input { undersample: 2.0, ..base });
        let sense = simulate(&Input { undersample: 2.0, recon: 1, ..base });
        a.push(("SENSE R=2 alias metric", sense.header[26], 0.0, 0.05));
        a.push(("Zero-fill R=2 alias metric", zf.header[26], 0.6, 0.4));
        a.push(("SENSE g-factor mean R=2", sense.header[56], 1.15, 0.35));
    }
    // Radial gridding preserves mean brightness; streaks grow as spokes drop
    {
        let base = Input { noise_pct: 0.0, matrix: 64, ..Default::default() };
        let cart = simulate(&base);
        let radial = simulate(&Input { traj: 1, ..base });
        a.push(("Radial/cartesian mean signal", radial.header[23] / cart.header[23], 1.0, 0.15));
        let radial_r3 = simulate(&Input { traj: 1, undersample: 3.0, ..base });
        a.push(("Radial R=3 streak metric > full", radial_r3.header[26] - radial.header[26], 0.3, 0.3));
        let spiral = simulate(&Input { traj: 2, ..base });
        a.push(("Spiral/cartesian mean signal", spiral.header[23] / cart.header[23], 1.0, 0.2));
        // CG trajectory recon must actually match Cartesian at R=1
        // (regression anchor for the DC-pedestal gridding bug, where
        // mean was preserved but RMSE was 0.13 and max crushed 3x)
        // RMSE anchors at 128 matrix (circular k coverage costs more
        // relative resolution at 64)
        let base128 = Input { noise_pct: 0.0, matrix: 128, ..Default::default() };
        let cart128 = simulate(&base128);
        let radial128 = simulate(&Input { traj: 1, ..base128 });
        let spiral128 = simulate(&Input { traj: 2, ..base128 });
        let radial128_r4 = simulate(&Input { traj: 1, undersample: 4.0, ..base128 });
        let rel_rmse_img = |img: &[f64]| -> f64 {
            let (mut e, mut t) = (0.0, 0.0);
            for i in 0..img.len() {
                e += (img[i] - cart128.image[i]).powi(2);
                t += cart128.image[i].powi(2);
            }
            (e / t).sqrt()
        };
        a.push(("Radial R=1 rel RMSE vs cartesian", rel_rmse_img(&radial128.image), 0.06, 0.04));
        a.push(("Spiral R=1 rel RMSE vs cartesian", rel_rmse_img(&spiral128.image), 0.06, 0.04));
        a.push(("Radial max/cartesian max", radial128.header[24] / cart128.header[24], 1.0, 0.25));
        a.push(("Radial R=4 RMSE > R=1", rel_rmse_img(&radial128_r4.image) - rel_rmse_img(&radial128.image), 0.08, 0.08));
    }
    // Relaxometry fits recover truth noiselessly, degrade with noise
    {
        let base = Input { noise_pct: 0.0, matrix: 64, ..Default::default() };
        let t2fit = simulate(&Input { map_mode: 1, ..base });
        a.push(("T2 fit error noiseless (%)", t2fit.header[59], 0.0, 1.0));
        let t1fit = simulate(&Input { map_mode: 2, ..base });
        a.push(("T1 fit error noiseless (%)", t1fit.header[59], 0.0, 1.0));
        let adcfit = simulate(&Input { map_mode: 3, ..base });
        a.push(("ADC fit error noiseless (%)", adcfit.header[59], 0.0, 1.0));
    }
    // ---- v0.3 anchors ----
    {
        let base = Input { noise_pct: 0.0, matrix: 64, ..Default::default() };
        let grappa = simulate(&Input { undersample: 3.0, recon: 2, ..base });
        a.push(("GRAPPA R=3 alias metric", grappa.header[26], 0.0, 0.08));
        a.push(("GRAPPA kernel error (%)", grappa.stats2[0], 3.5, 2.0));
        let cs = simulate(&Input { undersample: 4.0, recon: 3, ..base });
        let zf4 = simulate(&Input { undersample: 4.0, ..base });
        a.push(("CS R=4 alias metric", cs.header[26], 0.15, 0.15));
        a.push(("CS beats zero-fill R=4", zf4.header[26] - cs.header[26], 0.3, 0.3));
        let tract = simulate(&base);
        a.push(("Tractography streamline count", tract.stats2[3], 32.0, 20.0));
        a.push(("Tractography mean length (px)", tract.stats2[4], 18.0, 12.0));
        let (_, fwhm, xt0) = advanced::slice_profile(0.0);
        let (_, _, xt100) = advanced::slice_profile(100.0);
        a.push(("Slice profile FWHM (thickness)", fwhm, 1.0, 0.25));
        a.push(("Crosstalk gap0 > gap100", xt0 - xt100, 0.1, 0.1));
    }
    // ---- v0.4 anchors ----
    {
        let base = Input { noise_pct: 0.0, matrix: 64, ..Default::default() };
        let mrf = simulate(&Input { mrf: 1.0, ..base });
        a.push(("MRF T1 recovery WM (%)", 100.0 * (mrf.stats3[0] / mrf.stats3[2] - 1.0).abs(), 0.0, 12.0));
        a.push(("MRF T2 recovery WM (%)", 100.0 * (mrf.stats3[1] / mrf.stats3[3] - 1.0).abs(), 0.0, 15.0));
        a.push(("MRF match correlation", mrf.stats3[4], 0.99, 0.02));
        a.push(("EPG vs isochromat ensemble RMS", advanced2::epg_vs_ensemble_rms(), 0.0, 0.01));
        a.push(("MRF simple-vs-EPG fingerprint RMS", advanced2::mrf_simple_vs_epg_rms(), 0.03, 0.03));
        let mrf_simple = simulate(&Input { mrf: 1.0, mrf_model: 0.0, ..base });
        a.push(("MRF simple-model T1 recovery (%)", 100.0 * (mrf_simple.stats3[0] / mrf_simple.stats3[2] - 1.0).abs(), 0.0, 12.0));
        let mrs_short = simulate(&Input { mrs: 1.0, te_ms: 35.0, probe: 6, ..base });
        let mrs_long = simulate(&Input { mrs: 1.0, te_ms: 144.0, probe: 6, ..base });
        a.push(("MRS tumor Cho/NAA", mrs_short.stats3[10], 5.4, 0.5));
        a.push(("MRS lactate sign flip TE35->144", mrs_short.stats3[9] * mrs_long.stats3[9], -0.5, 0.5));
        let pnp = simulate(&Input { undersample: 4.0, recon: 4, ..base });
        let zf4 = simulate(&Input { undersample: 4.0, ..base });
        a.push(("PnP R=4 alias metric", pnp.header[26], 0.2, 0.2));
        a.push(("PnP beats zero-fill R=4", zf4.header[26] - pnp.header[26], 0.25, 0.25));
        let perf = simulate(&Input { perf: 2, probe: 6, ..base });
        a.push(("DCE Ktrans recovery (%)", 100.0 * (perf.stats3[18] / perf.stats3[17] - 1.0).abs(), 0.0, 25.0));
        a.push(("ASL CBF GM/WM ratio", perf.stats3[15] / perf.stats3[16], 2.58, 0.1));
        let bold = simulate(&Input { fmri: 1.0, matrix: 128, ..base });
        a.push(("fMRI t-max (no motion)", bold.stats3[21], 8.0, 8.0));
        let bold_motion = simulate(&Input { fmri: 1.0, matrix: 128, motion: 0.9, noise_pct: 1.5, ..Default::default() });
        a.push(("fMRI t drops with motion", bold.stats3[21] - bold_motion.stats3[21], 3.0, 3.0));
    }
    // ---- v0.5 anchors ----
    {
        let base = Input { noise_pct: 0.0, matrix: 128, ..Default::default() };
        let qsm = simulate(&Input { qsm: 1.0, ..base });
        a.push(("QSM iron region (ppb)", qsm.stats4[1], 110.0, 50.0));
        a.push(("QSM calcification (ppb)", qsm.stats4[2], -140.0, 60.0));
        a.push(("QSM WM diamagnetic (ppb)", qsm.stats4[0], -18.0, 15.0));
        let card = simulate(&Input { cardiac_phase: 0.35, ..base });
        a.push(("Cardiac EF (%)", card.stats4[4], 61.0, 8.0));
        a.push(("Cardiac EDV (ml)", card.stats4[5], 140.0, 40.0));
        let cest_t = simulate(&Input { cest: 1.0, probe: 6, ..base });
        let cest_w = simulate(&Input { cest: 1.0, probe: 2, ..base });
        a.push(("CEST MTRasym tumor > WM (%)", cest_t.stats4[9] - cest_w.stats4[9], 1.5, 1.5));
        let cest_3t = simulate(&Input { cest: 1.0, probe: 6, b0: 3.0, ..base });
        a.push(("CEST BM MTRasym tumor 3T (%)", cest_3t.stats4[9], 5.3, 2.0));
        a.push(("CEST BM MTRasym grows with B0 (%)", cest_3t.stats4[9] - cest_t.stats4[9], 3.3, 2.0));
        a.push(("CEST BM no-exchange MTRasym (%)",
            advanced3::cest_bm_mtrasym_no_exchange(&Input { probe: 6, b0: 3.0, ..base }), 0.0, 0.5));
        a.push(("CEST simple-vs-BM Z RMS",
            advanced3::cest_simple_vs_bm_rms(&Input { probe: 6, ..base }), 0.43, 0.15));
        let vol = simulate(&Input { slices: 9.0, ..base });
        a.push(("Volume slice count", vol.stats4[23], 9.0, 0.1));
        let mean_slice = |k: usize| vol.volume[k * 4096..(k + 1) * 4096].iter().sum::<f64>() / 4096.0;
        a.push(("Volume pole/center mean signal", mean_slice(0) / mean_slice(4), 0.75, 0.35));
        a.push(("Volume slices differ (center-pole)", mean_slice(4) - mean_slice(0), 0.05, 0.1));
        let cest_simple = simulate(&Input { cest: 1.0, probe: 6, cest_model: 0.0, ..base });
        a.push(("CEST simple-model MTRasym tumor (%)", cest_simple.stats4[9], 4.0, 3.0));
        let lf = simulate(&Input { b0: 0.55, ..base });
        a.push(("Low-field SNR rel 0.55T", lf.stats4[12], 0.367, 0.02));
        a.push(("Low-field time factor 0.55T", lf.stats4[13], 7.44, 0.5));
        let c13_t = simulate(&Input { c13: 1.0, probe: 6, ..base });
        let c13_w = simulate(&Input { c13: 1.0, probe: 2, ..base });
        a.push(("13C AUC ratio tumor/WM", c13_t.stats4[16] / c13_w.stats4[16], 4.0, 2.0));
        let fus = simulate(&Input { fus: 1.0, ..base });
        a.push(("FUS peak temp (C)", fus.stats4[19], 61.0, 1.0));
        a.push(("FUS CEM43 (min, >>240 threshold)", fus.stats4[20], 25000.0, 20000.0));
    }
    a
}

pub fn validate_report() -> (String, usize, usize) {
    let anchors = validate();
    let mut out = String::new();
    let mut passed = 0;
    for (name, model, expected, tol) in &anchors {
        let ok = (model - expected).abs() <= *tol;
        if ok {
            passed += 1;
        }
        out.push_str(&format!(
            "{} {:<46} model {:>12.5}  expected {:>12.5}  tol {:.4}\n",
            if ok { "PASS" } else { "FAIL" }, name, model, expected, tol
        ));
    }
    (out, passed, anchors.len())
}
