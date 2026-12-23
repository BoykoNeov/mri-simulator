//! Bloch-equation core: exact rotations + exact relaxation.
//!
//! dM/dt = gamma * (M x B) - (Mx xhat + My yhat)/T2 - (Mz - M0) zhat / T1
//!
//! In the rotating frame at the Larmor frequency the only field left is
//! the RF pulse B1 (during pulses) plus any off-resonance dB0 along z.
//! Every step here is the *exact* solution for a constant field over the
//! step (Rodrigues rotation about the effective field axis, then exact
//! exponential relaxation), so there is no integration error to tune away:
//! a 90-degree pulse puts Mz exactly to zero, an inversion nulls exactly
//! at TI = T1 ln 2, a spin echo refocuses static dephasing exactly.

/// Gyromagnetic ratio for 1H, gamma / 2pi, in MHz/T (CODATA / IUPAC).
pub const GAMMA_MHZ_PER_T: f64 = 42.577_478_518;
/// Fat-water chemical shift, ppm (main methylene peak).
pub const FAT_WATER_PPM: f64 = 3.5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Vec3 { x, y, z }
    }
    pub fn mxy(&self) -> f64 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
    pub fn norm(&self) -> f64 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }
}

/// Exact rotation of `m` about unit axis `axis` by `angle` rad (Rodrigues).
/// Sign convention: positive angle = right-hand rule about the axis.
/// An RF pulse about +x by +90 deg takes +z to -y in this convention;
/// magnitudes and echo behaviour are unaffected by the handedness choice
/// as long as pulses and precession use it consistently (they do).
pub fn rotate(m: Vec3, axis: Vec3, angle: f64) -> Vec3 {
    let (s, c) = angle.sin_cos();
    let dot = m.x * axis.x + m.y * axis.y + m.z * axis.z;
    // cross = axis x m
    let cx = axis.y * m.z - axis.z * m.y;
    let cy = axis.z * m.x - axis.x * m.z;
    let cz = axis.x * m.y - axis.y * m.x;
    Vec3::new(
        m.x * c + cx * s + axis.x * dot * (1.0 - c),
        m.y * c + cy * s + axis.y * dot * (1.0 - c),
        m.z * c + cz * s + axis.z * dot * (1.0 - c),
    )
}

/// Hard RF pulse: flip `flip_deg` about an axis in the xy-plane at
/// `phase_deg` from +x (0 = x-pulse, 90 = y-pulse).
pub fn rf_pulse(m: Vec3, flip_deg: f64, phase_deg: f64) -> Vec3 {
    let p = phase_deg.to_radians();
    let axis = Vec3::new(p.cos(), p.sin(), 0.0);
    rotate(m, axis, flip_deg.to_radians())
}

/// Free precession + relaxation for `dt_ms` with off-resonance `df_hz`.
/// Exact: rotate about z by 2*pi*df*dt, decay transverse by exp(-dt/T2),
/// recover longitudinal toward m0 by exp(-dt/T1).
pub fn free(m: Vec3, dt_ms: f64, t1_ms: f64, t2_ms: f64, m0: f64, df_hz: f64) -> Vec3 {
    if dt_ms <= 0.0 {
        return m;
    }
    let ang = 2.0 * std::f64::consts::PI * df_hz * dt_ms / 1000.0;
    let r = rotate(m, Vec3::new(0.0, 0.0, 1.0), ang);
    let e2 = (-dt_ms / t2_ms.max(1e-6)).exp();
    let e1 = (-dt_ms / t1_ms.max(1e-6)).exp();
    Vec3::new(r.x * e2, r.y * e2, m0 - (m0 - r.z) * e1)
}

/// One isochromat's full history through a pulse sequence.
#[derive(Clone, Copy, Debug)]
pub struct Pulse {
    pub t_ms: f64,
    pub flip_deg: f64,
    pub phase_deg: f64,
    /// Ideal spoiling just before this pulse (SPGR): leftover transverse
    /// magnetisation is destroyed, as the closed-form signal assumes.
    pub spoil: bool,
}

impl Pulse {
    fn apply(&self, mut m: Vec3) -> Vec3 {
        if self.spoil {
            m = Vec3::new(0.0, 0.0, m.z);
        }
        rf_pulse(m, self.flip_deg, self.phase_deg)
    }
}

/// Simulate a single spin, sampling M every `dt_ms` up to `t_end_ms`.
/// Pulses are instantaneous (hard-pulse approximation).
pub fn simulate_spin(
    pulses: &[Pulse],
    t_end_ms: f64,
    dt_ms: f64,
    t1_ms: f64,
    t2_ms: f64,
    m0: f64,
    df_hz: f64,
    m_start: Vec3,
) -> Vec<(f64, Vec3)> {
    let steps = ((t_end_ms / dt_ms).ceil() as usize).max(1);
    let mut out = Vec::with_capacity(steps + 1);
    let mut m = m_start;
    let mut t = 0.0;
    let mut pi = 0usize;
    // apply any pulses at t<=0 first
    while pi < pulses.len() && pulses[pi].t_ms <= 0.0 {
        m = pulses[pi].apply(m);
        pi += 1;
    }
    out.push((0.0, m));
    for _ in 0..steps {
        let t_next = (t + dt_ms).min(t_end_ms);
        // advance to each pulse inside (t, t_next], applying it exactly
        while pi < pulses.len() && pulses[pi].t_ms <= t_next {
            let tp = pulses[pi].t_ms;
            if tp > t {
                m = free(m, tp - t, t1_ms, t2_ms, m0, df_hz);
                t = tp;
            }
            m = pulses[pi].apply(m);
            pi += 1;
        }
        if t_next > t {
            m = free(m, t_next - t, t1_ms, t2_ms, m0, df_hz);
            t = t_next;
        }
        out.push((t, m));
        if t >= t_end_ms {
            break;
        }
    }
    out
}

/// Ensemble signal |<Mxy>| for a voxel: many isochromats with a Lorentzian
/// off-resonance spread chosen so the FID decays with T2* while each spin
/// keeps its true T2. 1/T2* = 1/T2 + 1/T2'. The Lorentzian is sampled by
/// tan() quantiles; its characteristic function is exactly exp(-2 pi * gamma_lor * |t|), so
/// setting gamma_lor = 1/(2 pi T2') reproduces exp(-t/T2') exactly.
/// Deterministic quantiles (no RNG) -> reproducible curves.
pub fn ensemble_signal(
    pulses: &[Pulse],
    t_end_ms: f64,
    dt_ms: f64,
    t1_ms: f64,
    t2_ms: f64,
    t2star_ms: f64,
    m0: f64,
    m_start: Vec3,
    n_spins: usize,
) -> Vec<(f64, f64)> {
    let inv_t2p = (1.0 / t2star_ms.max(1e-6) - 1.0 / t2_ms.max(1e-6)).max(0.0);
    // Lorentzian HWHM in Hz: decay exp(-t/T2') with t in ms ->
    // exp(-2 pi * hwhm * t_s) => hwhm = 1000 / (2 pi T2'_ms)
    let hwhm_hz = if inv_t2p > 0.0 {
        1000.0 * inv_t2p / (2.0 * std::f64::consts::PI)
    } else {
        0.0
    };
    let steps = ((t_end_ms / dt_ms).ceil() as usize).max(1);
    let mut sum = vec![(0.0f64, 0.0f64); steps + 1];
    for i in 0..n_spins {
        // deterministic Lorentzian quantiles, clipped to avoid absurd tails
        let u = (i as f64 + 0.5) / n_spins as f64;
        let df = if hwhm_hz > 0.0 {
            (hwhm_hz * (std::f64::consts::PI * (u - 0.5)).tan()).clamp(-4000.0, 4000.0)
        } else {
            0.0
        };
        let traj = simulate_spin(pulses, t_end_ms, dt_ms, t1_ms, t2_ms, m0, df, m_start);
        for (k, (_, m)) in traj.iter().enumerate() {
            if k < sum.len() {
                sum[k].0 += m.x;
                sum[k].1 += m.y;
            }
        }
    }
    let inv = 1.0 / n_spins as f64;
    (0..=steps)
        .map(|k| {
            let t = (k as f64 * dt_ms).min(t_end_ms);
            let (sx, sy) = sum[k];
            (t, ((sx * inv).powi(2) + (sy * inv).powi(2)).sqrt())
        })
        .collect()
}

/// Ernst angle (deg) maximising SPGR steady-state signal: cos a = exp(-TR/T1).
pub fn ernst_angle_deg(tr_ms: f64, t1_ms: f64) -> f64 {
    (-tr_ms / t1_ms).exp().acos().to_degrees()
}

/// Inversion-recovery null time for long TR: TI = T1 ln 2.
pub fn ir_null_ti_ms(t1_ms: f64) -> f64 {
    t1_ms * std::f64::consts::LN_2
}

/// Larmor frequency in MHz at field b0 (tesla).
pub fn larmor_mhz(b0: f64) -> f64 {
    GAMMA_MHZ_PER_T * b0
}

/// Fat-water frequency offset in Hz at field b0.
pub fn chem_shift_hz(b0: f64) -> f64 {
    FAT_WATER_PPM * 1e-6 * larmor_mhz(b0) * 1e6
}
