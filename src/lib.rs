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
pub mod reference;
pub mod tse;
pub mod validate;
#[cfg(target_arch = "wasm32")]
pub mod wasm;

use bloch::{chem_shift_hz, ernst_angle_deg, larmor_mhz, Pulse, Vec3};
use fft::C;
pub use validate::{validate, validate_report};
use tse::Train;
use phantom::{is_solid, solid_on_slice, phantom_at_z, slice_to_body, Voxel, MM_PER_UNIT, TISSUE_BASE, N_TISSUES};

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
    /// echoes per excitation for SE/IR: 1 = conventional spin echo, more = turbo
    pub etl: f64,
    /// echo spacing of the turbo train
    pub esp_ms: f64,
    /// refocusing flip angle of the turbo train
    pub refoc_deg: f64,
    /// Slice orientation: 0 axial, 1 sagittal, 2 coronal (brain and knee; the
    /// knee's reference slice is sagittal)
    pub plane: usize,
    /// Slice centre along the plane's normal, mm: toward the top (axial),
    /// the patient's left (sagittal) or the back (coronal)
    pub slice_pos_mm: f64,
    /// Slice (or 3D partition) thickness, mm
    pub slice_mm: f64,
    /// Internal: stack position -1..1 for the 2D phantoms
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
            fus: 0.0, mrf_model: 1.0, cest_model: 1.0,
            etl: 1.0, esp_ms: 10.0, refoc_deg: 180.0,
            plane: 0, slice_pos_mm: 0.0, slice_mm: 5.0, slice_z: 0.0, in_volume: false,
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
        self.refoc_deg = self.refoc_deg.clamp(60.0, 180.0);
        self.slice_mm = self.slice_mm.clamp(1.0, 20.0);
        self.plane = self.plane.min(2);
        self.slice_pos_mm = self.slice_pos_mm.clamp(-120.0, 120.0);
        if !is_solid(self.phantom) {
            // grid and abdomen are single pictures
            self.plane = 0;
            self.slice_pos_mm = 0.0;
        }
        // an echo needs time for its readout (1/bandwidth) plus the
        // refocusing pulse and crushers
        self.esp_ms = self.esp_ms.clamp(4.0, 30.0).max(1000.0 / self.bandwidth + 3.0);
        // the train has to end before the next excitation (or inversion)
        let room = self.tr_ms - if self.seq == SEQ_IR { self.ti_ms } else { 0.0 };
        self.etl = self.etl.round().clamp(1.0, 32.0)
            .min((room / self.esp_ms).floor()).max(1.0);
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

/// `tissue_props` as the chosen sequence sees them: fat keeps its signal
/// longer in a turbo train (see `tse::fat_train_t2`).
pub fn sequence_props(inp: &Input, tissue: usize, enhance: f64) -> Props {
    let mut p = tissue_props(tissue, inp.b0, inp.gd, enhance);
    if tissue == phantom::T_FAT as usize {
        if let Some(t) = Train::of(inp) {
            p.t2 = tse::fat_train_t2(p.t2, t.esp);
        }
    }
    p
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
    sequence_signal_fa(inp, p, df_hz, flow_cm_s, 0.0, 0.0, 1.0)
}

/// As `sequence_signal`, with diffusion-tensor anisotropy for DWI:
/// apparent ADC along the (in-plane) gradient direction from the voxel tensor.
/// `fiber_in_plane` is the length of the fibre direction within the image.
pub fn sequence_signal_fa(
    inp: &Input,
    p: &Props,
    df_hz: f64,
    flow_cm_s: f64,
    fa: f64,
    fiber_angle_deg: f64,
    fiber_in_plane: f64,
) -> (f64, f64) {
    let tr = inp.tr_ms;
    let te = inp.te_ms;
    let e1 = (-tr / p.t1).exp();
    // local T2* shortened by intra-voxel field gradient ~ |df|
    let r2star = 1.0 / p.t2star + 0.35 * df_hz.abs() / 1000.0;
    let t2star_local = 1.0 / r2star;
    let v_mm_s = flow_cm_s.abs() * inp.flow * 10.0;
    let slice_mm = inp.slice_mm;
    if let Some(t) = Train::of(inp) {
        let r = tse::response(&t, inp, p);
        let washout = (v_mm_s * (t.te_eff() / 2000.0) / slice_mm).clamp(0.0, 1.0);
        let s = p.pd * r.mz.abs() * r.echoes[t.centre - 1] * (1.0 - 0.88 * washout);
        return (s, if r.mz < 0.0 { std::f64::consts::PI } else { 0.0 });
    }
    match inp.seq {
        SEQ_SE | SEQ_DWI => {
            let mut s = p.pd * (1.0 - e1) * (-te / p.t2).exp();
            if inp.seq == SEQ_DWI {
                // ADC = perp + (par - perp) cos^2, and tilting the fibre out of
                // the image scales cos^2 by the in-plane part squared
                let along = |angle| advanced::directional_adc(p.adc, fa, inp.dti_angle, angle);
                let w = fiber_in_plane * fiber_in_plane;
                let adc_dir = w * along(fiber_angle_deg) + (1.0 - w) * along(inp.dti_angle + 90.0);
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

/// Through-slice sampling of a solid phantom: (offset mm, weight) pairs, weights
/// summing to 1. 2D slices follow the RF profile, 3D partitions a box.
fn slice_samples(inp: &Input) -> Vec<(f64, f64)> {
    if !is_solid(inp.phantom) {
        return vec![(0.0, 1.0)];
    }
    let slab = inp.slice_mode == 1;
    let half = if slab { 0.5 } else { 0.75 }; // in slice thicknesses
    let count = ((2.0 * half * inp.slice_mm / 1.5).ceil() as usize).clamp(3, 15) | 1;
    let mut samples: Vec<(f64, f64)> = (0..count)
        .map(|i| {
            let u = half * ((2 * i + 1) as f64 / count as f64 - 1.0);
            (u * inp.slice_mm, if slab { 1.0 } else { advanced::slice_weight(u) })
        })
        .collect();
    let sum: f64 = samples.iter().map(|s| s.1).sum();
    samples.iter_mut().for_each(|s| s.1 /= sum);
    samples
}

/// Side of the scout images.
pub const SCOUT: usize = 96;
/// Most slices kept in the stored stack.
pub const STACK_MAX: usize = 24;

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
    pub volume: Vec<f64>,        // STACK_MAX x 64 x 64 slice stack
    /// tissue labels of the two planes orthogonal to the slice, through the
    /// head centre: 2 x SCOUT x SCOUT (see `scouts`)
    pub scout: Vec<f64>,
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
    // turbo spin echo: which relaxation group each voxel's water belongs to,
    // because every tissue decays differently along the echo train
    let train = Train::of(&inp);
    let mut groups: Vec<Props> = Vec::new();
    let mut water_parts: Vec<Vec<C>> = Vec::new(); // water image per group
    let samples = slice_samples(&inp);
    // a head has millions of samples but few distinct (tissue, uptake) pairs
    let mut known: Vec<(u8, f64, Props)> = Vec::new();
    let mut props_of = |tissue: u8, enhance: f64| -> Props {
        if let Some(k) = known.iter().position(|k| k.0 == tissue && k.1 == enhance) {
            return known[k].2;
        }
        let p = sequence_props(&inp, tissue as usize, enhance);
        known.push((tissue, enhance, p));
        p
    };
    let mut in_plane_map = vec![1.0f64; n * n];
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
            let voxel_at = |offset_mm: f64| -> Voxel {
                if is_solid(inp.phantom) {
                    solid_on_slice(inp.phantom, inp.plane, x, y, (inp.slice_pos_mm + offset_mm) / MM_PER_UNIT)
                } else {
                    phantom_at_z(inp.phantom, x, y, inp.slice_z)
                }
            };
            // labels and maps describe the middle of the slice
            let v = voxel_at(0.0);
            let idx = iy * n + ix;
            tissue_map[idx] = v.tissue as f64;
            adc_map[idx] = TISSUE_BASE[v.tissue as usize][4];
            fa_map[idx] = v.fa;
            angle_map[idx] = v.fiber_angle_deg;
            in_plane_map[idx] = v.fiber_in_plane;
            df_est_map[idx] = v.df_ppm * inp.shim * larmor;
            let mut metal_ppm = 0.0;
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
                    metal_ppm = inp.metal * 60.0 * a3 * (3.0 * dy * dy / r2 - 1.0);
                }
            }
            df_map[idx] = (v.df_ppm * inp.shim + metal_ppm) * larmor; // ppm * MHz = Hz
            if in_implant {
                continue; // no protons, no signal
            }
            // the voxel signal is the complex average through the slice
            // (partial volume), weighted by the slice profile
            for &(offset, weight) in &samples {
                let v = if offset == 0.0 { v } else { voxel_at(offset) };
                if v.tissue == phantom::T_AIR {
                    continue;
                }
                let df_hz = (v.df_ppm * inp.shim + metal_ppm) * larmor;
                let ff = v.fat_frac.clamp(0.0, 1.0);
                if ff < 1.0 {
                    let p = props_of(v.tissue, v.enhance);
                    let (mag, phase) = sequence_signal_fa(
                        &inp, &p, df_hz, v.flow_cm_s, v.fa, v.fiber_angle_deg, v.fiber_in_plane);
                    let s = C::polar(weight * mag * (1.0 - ff) * v.pd_scale, phase);
                    water[idx] = water[idx] + s;
                    if train.is_some() {
                        let same = |q: &Props| q.t1 == p.t1 && q.t2 == p.t2;
                        let g = groups.iter().position(same).unwrap_or_else(|| {
                            groups.push(p);
                            water_parts.push(vec![C::default(); n * n]);
                            groups.len() - 1
                        });
                        water_parts[g][idx] = water_parts[g][idx] + s;
                    }
                }
                if ff > 0.0 {
                    let pf = props_of(phantom::T_FAT, 0.02);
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
                    fat[idx] = fat[idx] + C::polar(weight * mag * ff * v.pd_scale * sat, phase + fw_phase);
                }
            }
        }
    }

    // ---- Dixon fat-water separation (maps always; image if enabled) ----
    let (dixon_water, dixon_fat, dixon_error_pct) =
        advanced::dixon_separate(&water, &fat, &df_map, &df_est_map, chem_hz);
    if inp.dixon > 0.5 {
        // display the separated water image; fat image suppressed,
        // swaps/leakage near metal remain visible. The tissue groups keep
        // their shares; what leaks in decays like the fat it came from.
        if train.is_some() {
            groups.push(sequence_props(&inp, phantom::T_FAT as usize, 0.02));
            let mut leak = dixon_water.clone();
            for part in water_parts.iter_mut() {
                for i in 0..n * n {
                    let whole = water[i].abs();
                    if whole > 1e-9 {
                        // complex ratio separated / original water
                        let ratio = dixon_water[i] * water[i].conj() * (1.0 / (whole * whole));
                        part[i] = part[i] * ratio;
                    }
                    leak[i] = leak[i] - part[i];
                }
            }
            water_parts.push(leak);
        }
        water = dixon_water.clone();
        fat = vec![C::default(); n * n];
    }
    // ---- off-resonance geometric distortion (before readout) ----
    // Cartesian: df / (Hz per pixel) along the readout, small except near
    // metal, where it gives the familiar pile-up and stretching that the
    // spin-echo 180 cannot undo. Single-shot EPI: along phase-encode,
    // whose bandwidth per pixel is only 1/T_acq, so ~100x larger.
    let epi_esp_ms = (125.0 / inp.bandwidth).clamp(0.2, 2.0);
    // A turbo train filters each tissue separately, so there the (linear)
    // displacement is applied inside weighted_kspace instead.
    let filtered = train.filter(|_| inp.traj == 0);
    let metal_shift: Option<Vec<f64>> = (inp.metal > 0.0 && inp.traj == 0)
        // sign: low-frequency signal (fat) moves toward +x, see the ramp
        .then(|| df_map.iter().map(|df| -df / inp.bandwidth).collect());
    let displace = |img: Vec<C>| match &metal_shift {
        Some(shift) => advanced::distort(&img, n, shift, false),
        None => img,
    };
    if inp.epi > 0.5 && inp.traj == 0 {
        water = advanced::epi_warp(&water, n, &df_map, epi_esp_ms);
        fat = advanced::epi_warp(&fat, n, &df_map, epi_esp_ms);
    } else if filtered.is_none() {
        water = displace(water);
        fat = displace(fat);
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
        for v in water.iter_mut().chain(fat.iter_mut()).chain(water_parts.iter_mut().flatten()) {
            *v = *v * slice_signal_factor;
        }
    }
    let snr_factor = if inp.slice_mode == 1 { inp.slices.sqrt() } else { 1.0 };
    // one slice occupies its echo train (plus preparation) or ~70 ms
    let slice_ms = train.map_or(70.0, |t| (t.duration() + 15.0).max(70.0));
    let max_slices_per_tr = (inp.tr_ms / slice_ms).floor().max(1.0);
    let packages = if inp.slice_mode == 1 {
        1.0
    } else {
        (inp.slices / max_slices_per_tr).ceil()
    };

    // ---- to k-space; chemical shift displaces fat along readout (x) ----
    let (mut kspace, kfat) = if let Some(t) = filtered {
        let order = tse::echo_order(n, pf_first_row(&inp, n), &t);
        let weights = |p: &Props| tse::row_weights(&order, &t, &tse::response(&t, &inp, p).echoes);
        let w: Vec<Vec<f64>> = groups.iter().map(weights).collect();
        let pf = sequence_props(&inp, phantom::T_FAT as usize, 0.02);
        (
            tse::weighted_kspace(&water_parts, n, &w, &displace),
            tse::weighted_kspace(std::slice::from_ref(&fat), n, &[weights(&pf)], &displace),
        )
    } else {
        (fft::image_to_kspace(&water, n), fft::image_to_kspace(&fat, n))
    };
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
        let p = sequence_props(&inp, t, enhance);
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
    // One k-space line per TR, except: SE/IR fill ETL lines per TR, DWI is
    // single-shot EPI (one TR per direction set). See docs/MODEL.md.
    let etl = train.map_or(1.0, |t| t.etl as f64);
    // a train is played out whole, so turbo scans take whole shots
    let excitations = |lines: f64| if train.is_some() { (lines / etl).ceil() } else { lines };
    let scan_time = if inp.epi > 0.5 && inp.traj == 0 {
        inp.tr_ms * inp.nex / 1000.0 // single-shot EPI: whole image per TR
    } else if inp.traj > 0 {
        // one spoke/interleave per TR, or per echo of a turbo train
        let shots = traj_samples;
        match inp.seq {
            SEQ_SE | SEQ_IR => inp.tr_ms * excitations(shots) * inp.nex / 1000.0,
            SEQ_DWI => inp.tr_ms * 2.0 * inp.nex / 1000.0,
            _ => inp.tr_ms * shots * inp.nex / 1000.0,
        }
    } else {
        match inp.seq {
            SEQ_SE | SEQ_IR => inp.tr_ms * excitations(lines) * inp.nex / 1000.0,
            SEQ_DWI => inp.tr_ms * 2.0 * inp.nex / 1000.0,
            _ => inp.tr_ms * lines * inp.nex / 1000.0,
        }
    };
    let scan_time = scan_time
        * if inp.slice_mode == 1 { inp.slices } else { packages };
    // RF energy adds per pulse: sum of flip^2, not (sum of flips)^2
    let sq = |a: f64| a * a;
    let se_energy = sq(90.0) + sq(180.0);
    let echo_energy = train.map_or(se_energy, |t| {
        sq(90.0) + (0..t.etl).map(|k| sq(t.flip(k))).sum::<f64>()
    });
    let flip_energy = match inp.seq {
        SEQ_SE | SEQ_DWI => echo_energy,
        SEQ_IR => echo_energy + sq(180.0),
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
    let null_ti = |p: &Props| match train {
        // recovery starts at the end of the train, from what it leaves behind
        Some(t) => t.null_ti(inp.tr_ms, p),
        None => p.t1 * (2.0 / (1.0 + (-inp.tr_ms / p.t1).exp())).ln(),
    };
    header[16] = null_ti(&p_csf);
    header[17] = null_ti(&p_fat);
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
    header[50] = (70.0 * inp.flow * 10.0 * inp.tr_ms / 1000.0 / inp.slice_mm).clamp(0.0, 1.0);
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
            // streamlines live in the image: fibres crossing it end them
            let fa_in_plane: Vec<f64> = fa_map.iter().zip(&in_plane_map).map(|(f, m)| f * m).collect();
            advanced::tractography(&angle_map, &fa_in_plane, &tissue_map, n, inp.crossing > 0.5)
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
    // turbo spin echo: ETL and spacing after limits, effective TE, the echo on
    // the k-space centre, white-matter blur along phase encode (1 = none)
    stats2[11] = etl;
    stats2[12] = train.map_or(inp.te_ms, |t| t.te_eff());
    stats2[13] = train.map_or(1.0, |t| t.centre as f64);
    stats2[14] = filtered.map_or(1.0, |t| {
        let order = tse::echo_order(n, 0, &t);
        let p = sequence_props(&inp, phantom::T_WM as usize, 0.02);
        let w = tse::row_weights(&order, &t, &tse::response(&t, &inp, &p).echoes);
        tse::psf_fwhm_px(&w) / tse::psf_fwhm_px(&vec![1.0; n])
    });
    stats2[15] = inp.esp_ms;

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
        let r = {
            // the iron and calcium sources sit on the reference axial slice
            let reference = inp.phantom == 0 && inp.plane == 0 && inp.slice_pos_mm.abs() < 10.0;
            advanced3::qsm(&tissue_map, n, reference)
        };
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
            if train.is_some() {
                continue; // filled below from one long echo train
            }
            let p = tissue_props(t, inp.b0, inp.gd, CURVE_ENHANCE[ci]);
            let probe = Input { te_ms: te.max(0.5), tr_ms: inp.tr_ms.max(te + 5.0), ..inp };
            te_curves[ci].push(sequence_signal(&probe, &p, 0.0, 0.0).0);
        }
    }
    if let Some(t) = train {
        for (ci, &tissue) in CURVE_TISSUES.iter().enumerate() {
            let p = sequence_props(&inp, tissue, CURVE_ENHANCE[ci]);
            te_curves[ci] = t.te_curve(&inp, &p, &curve_x_te).iter().map(|v| p.pd * v.abs()).collect();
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
            let p = sequence_props(&inp, t, CURVE_ENHANCE[ci]);
            let te_ms = if train.is_some() { inp.te_ms } else { inp.te_ms.min(tr * 0.9) };
            let probe = Input { tr_ms: tr, te_ms, ..inp };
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
    let mut volume = vec![0.0f64; STACK_MAX * 64 * 64];
    let mut vol_count = 0usize;
    if !inp.in_volume && inp.slices > 1.0 {
        vol_count = (inp.slices.round() as usize).min(STACK_MAX);
        let spacing = slice_spacing_mm(&inp);
        for k in 0..vol_count {
            let from_centre = k as f64 - (vol_count - 1) as f64 / 2.0;
            let sub = Input {
                matrix: 64, in_volume: true,
                slice_pos_mm: inp.slice_pos_mm + from_centre * spacing,
                slice_z: 2.0 * from_centre / (vol_count - 1) as f64,
                mrf: 0.0, mrs: 0.0, perf: 0, fmri: 0.0, qsm: 0.0,
                cest: 0.0, c13: 0.0, fus: 0.0, tracts: 0.0,
                cardiac_phase: -1.0, map_mode: 0, dixon: 0.0, epi: 0.0,
                ..inp
            };
            // slices beyond the phantom stay empty
            if is_solid(inp.phantom) && sub.slice_pos_mm.abs() > MM_PER_UNIT {
                continue;
            }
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
        scout: if inp.in_volume { Vec::new() } else { scouts(&inp) },
    }
}

/// Distance between slice centres: 2D slices leave the gap, 3D partitions touch.
pub fn slice_spacing_mm(inp: &Input) -> f64 {
    inp.slice_mm * if inp.slice_mode == 1 { 1.0 } else { 1.0 + inp.gap_pct / 100.0 }
}

/// Tissue labels of the other two planes through the phantom's centre, for slice
/// planning: axial -> sagittal, coronal; sagittal -> axial, coronal;
/// coronal -> axial, sagittal. Always the full 240 mm. Zero for the 2D phantoms.
fn scouts(inp: &Input) -> Vec<f64> {
    let mut out = vec![0.0; 2 * SCOUT * SCOUT];
    if is_solid(inp.phantom) {
        let planes = (0..3).filter(|&p| p != inp.plane);
        for (map, plane) in out.chunks_mut(SCOUT * SCOUT).zip(planes) {
            for (i, t) in map.iter_mut().enumerate() {
                let at = |k: usize| (k as f64 + 0.5) / SCOUT as f64 * 2.0 - 1.0;
                *t = solid_on_slice(inp.phantom, plane, at(i % SCOUT), at(i / SCOUT), 0.0).tissue as f64;
            }
        }
    }
    out
}

/// Image point in the axes of the phantom's reference slice (across, down,
/// through), for labs that act at a fixed place.
pub(crate) fn reference_point(inp: &Input, x: f64, y: f64) -> [f64; 3] {
    let [bx, by, bz] = slice_to_body(inp.plane, x, y, inp.slice_pos_mm / MM_PER_UNIT);
    if inp.phantom == 1 { [by, -bz, bx] } else { [bx, by, bz] }
}

/// Image-domain noise sigma (signal units). Proxy scaling, documented:
/// SNR ~ B0 * voxel_volume * sqrt(N_phase * NEX / bandwidth_per_pixel), so at
/// fixed FOV sigma grows as N^1.5 and at fixed N as 1/FOV^2. Normalised so
/// that noise_pct = 1 at 1.5 T, 128 matrix, 240 FOV, 5 mm, 250 Hz/px gives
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
        * (5.0 / inp.slice_mm)
}

/// First (most negative) ky measured for the current partial-Fourier fraction.
fn pf_first_ky(inp: &Input, n: usize) -> f64 {
    -(2.0 * inp.partial_fourier - 1.0) * n as f64 / 2.0
}

/// The same limit as a row index: the first row with ky >= pf_first_ky.
fn pf_first_row(inp: &Input, n: usize) -> usize {
    (pf_first_ky(inp, n) + n as f64 / 2.0).ceil().max(0.0) as usize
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
    let p = sequence_props(inp, inp.probe, 0.5);
    let pd = p.pd.max(0.05);
    // turbo spin echo: optional inversion, 90, then the CPMG train
    let turbo = Train::of(inp).map(|t| {
        let mut pulses = Vec::new();
        let mut t0 = 0.0;
        if inp.seq == SEQ_IR {
            pulses.push(Pulse { t_ms: 0.0, flip_deg: 180.0, phase_deg: 0.0, spoil: false });
            t0 = inp.ti_ms;
        }
        pulses.push(Pulse { t_ms: t0, flip_deg: 90.0, phase_deg: 0.0, spoil: false });
        pulses.extend((0..t.etl).map(|k| Pulse {
            t_ms: t0 + (k as f64 + 0.5) * t.esp, flip_deg: t.flip(k), phase_deg: 90.0, spoil: false,
        }));
        (pulses, t0 + t.duration() + 0.45 * t.esp, Vec3::new(0.0, 0.0, pd))
    });
    let (pulses, t_end, m_start) = if let Some(t) = turbo { t } else { match inp.seq {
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
    } };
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
    v.extend_from_slice(&out.scout);
    v
}
