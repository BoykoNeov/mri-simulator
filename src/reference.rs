//! Reference solvers for validation. Each solves the same physics as the
//! simulator by a different method, so agreement is evidence and not a copy.
//! Slow by design; nothing here is used to make images.

use std::f64::consts::{LN_2, TAU};

type M13 = [[f64; 13]; 13];

fn mul(a: &M13, b: &M13) -> M13 {
    let mut c = [[0.0; 13]; 13];
    for i in 0..13 {
        for k in 0..13 {
            if a[i][k] != 0.0 {
                for j in 0..13 {
                    c[i][j] += a[i][k] * b[k][j];
                }
            }
        }
    }
    c
}

/// Water Mz after 33 s of continuous saturation, from Bloch-McConnell
/// equations propagated in time from thermal equilibrium (matrix exponential
/// by Taylor series and repeated squaring). The simulator instead solves the
/// steady state as a linear system.
/// Pools: (fraction, shift ppm, T1 s, T2 s, k pool->water /s), water first.
pub fn cest_water_mz(pools: &[(f64, f64, f64, f64, f64); 4], b0: f64, b1_ut: f64, offset_ppm: f64) -> f64 {
    let w1 = TAU * 42.58 * b1_ut;
    // state: Mx of all pools, My of all pools, Mz of all pools, constant 1
    let (x, y, z) = (0usize, 4usize, 8usize);
    let mut g: M13 = [[0.0; 13]; 13];
    for (p, &(f, shift, t1, t2, k_out)) in pools.iter().enumerate() {
        let dw = TAU * 42.58 * b0 * (offset_ppm - shift);
        g[x + p][x + p] -= 1.0 / t2;
        g[y + p][y + p] -= 1.0 / t2;
        g[z + p][z + p] -= 1.0 / t1;
        g[z + p][12] += f / t1;
        g[x + p][y + p] += dw;
        g[y + p][x + p] -= dw;
        g[y + p][z + p] += w1;
        g[z + p][y + p] -= w1;
        if p > 0 {
            let k_in = k_out * f / pools[0].0; // detailed balance
            for c in [x, y, z] {
                g[c + p][c + p] -= k_out;
                g[c][c + p] += k_out;
                g[c][c] -= k_in;
                g[c + p][c] += k_in;
            }
        }
    }
    let dt = 1e-6;
    let mut term: M13 = [[0.0; 13]; 13];
    for (i, row) in term.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let mut prop = term;
    for order in 1..=10 {
        term = mul(&term, &g);
        for i in 0..13 {
            for j in 0..13 {
                term[i][j] *= dt / order as f64;
                prop[i][j] += term[i][j];
            }
        }
    }
    for _ in 0..25 {
        prop = mul(&prop, &prop);
    }
    // apply to equilibrium: Mz = pool fraction
    prop[z][12] + (0..4).map(|p| prop[z][z + p] * pools[p].0).sum::<f64>()
}

/// Steady-state water Mz with no exchange: the textbook direct-saturation
/// formula (1 + (dw T2)^2) / (1 + (dw T2)^2 + w1^2 T1 T2).
pub fn direct_saturation_mz(t1: f64, t2: f64, b0: f64, b1_ut: f64, offset_ppm: f64) -> f64 {
    let d = 1.0 + (TAU * 42.58 * b0 * offset_ppm * t2).powi(2);
    d / (d + (TAU * 42.58 * b1_ut).powi(2) * t1 * t2)
}

/// Lactate/pyruvate area ratio over `t_end` seconds: RK4 on the two-pool rate
/// equations, with the areas integrated as extra state variables.
pub fn c13_auc_ratio(kpl: f64, t1_pyr: f64, t1_lac: f64, flip_loss: f64, t_end: f64) -> f64 {
    let rate = |s: [f64; 4]| -> [f64; 4] {
        [
            -(kpl + 1.0 / t1_pyr + flip_loss) * s[0],
            kpl * s[0] - (1.0 / t1_lac + flip_loss) * s[1],
            s[0],
            s[1],
        ]
    };
    let add = |s: [f64; 4], k: [f64; 4], h: f64| -> [f64; 4] { std::array::from_fn(|i| s[i] + h * k[i]) };
    let steps = 9000;
    let h = t_end / steps as f64;
    let mut s = [1.0, 0.0, 0.0, 0.0];
    for _ in 0..steps {
        let k1 = rate(s);
        let k2 = rate(add(s, k1, h / 2.0));
        let k3 = rate(add(s, k2, h / 2.0));
        let k4 = rate(add(s, k3, h));
        s = std::array::from_fn(|i| s[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
    }
    s[3] / s[2]
}

/// Exponential integral E1: power series for small x, continued fraction
/// (evaluated bottom-up) for large x, where the series would cancel badly.
fn e1(x: f64) -> f64 {
    if x > 2.0 {
        let tail = (1..=200).rev().fold(0.0, |t, k| {
            let k = k as f64;
            k / (1.0 + k / (x + t))
        });
        return (-x).exp() / (x + tail);
    }
    let (mut term, mut sum) = (1.0, 0.0);
    for k in 1..60 {
        term *= -x / k as f64;
        sum += term / k as f64;
    }
    -0.577_215_664_901_532_9 - x.ln() - sum
}

/// Closed-form CEM43 dose (minutes) for T(t) = 37 + rise (1 - exp(-t/tau)).
/// Substituting u = rise ln(1/R) exp(-t/tau) turns the dose integral into
/// exponential integrals, split where T crosses 43 C (R = 0.25 -> 0.5).
pub fn cem43_min(rise: f64, tau_s: f64, t_end_s: f64) -> f64 {
    let part = |ln_inv_r: f64, t0: f64, t1: f64| -> f64 {
        let u = |t: f64| rise * ln_inv_r * (-t / tau_s).exp();
        (ln_inv_r * (37.0 + rise - 43.0)).exp() * tau_s * (e1(u(t1)) - e1(u(t0)))
    };
    let t43 = if rise > 6.0 { (-tau_s * (1.0 - 6.0 / rise).ln()).min(t_end_s) } else { t_end_s };
    (part(2.0 * LN_2, 0.0, t43) + part(LN_2, t43, t_end_s)) / 60.0
}

#[cfg(test)]
mod tests {
    #[test]
    fn e1_matches_tabulated_values() {
        // Abramowitz & Stegun table 5.1
        for (x, want) in [(0.5, 0.559_773_6), (1.0, 0.219_383_9), (5.0, 0.001_148_296), (10.0, 4.156_969e-6)] {
            let got = super::e1(x);
            assert!((got / want - 1.0).abs() < 1e-6, "E1({x}) = {got}");
        }
        assert!((super::e1(2.0) / super::e1(2.0 + 1e-12) - 1.0).abs() < 1e-9);
    }
}

/// Turbo spin echo by brute force: isochromats spread evenly over one crusher
/// cycle, exact rotations, whole TRs repeated until steady. Returns Mz just
/// before the 90 and the echo amplitudes, both in units of M0 (Mxy is spoiled
/// after each train). The simulator uses extended phase graphs instead.
/// `flips` are the refocusing angles; `ti` adds an inversion before the 90.
/// Refocusing below 180 leaves Mz striped along the crusher. `keep_stripes`
/// carries the stripes into the next TR, where they give faint extra echoes;
/// otherwise only their mean survives, which is what the simulator assumes.
pub fn tse_isochromats(
    t1: f64, t2: f64, tr: f64, esp: f64, flips: &[f64], ti: Option<f64>, keep_stripes: bool,
) -> (f64, Vec<f64>) {
    use crate::bloch::{free, rf_pulse, Vec3};
    // more spins than twice the highest dephasing order: the average is exact
    let spins = 4 * flips.len() + 8;
    let train = esp * flips.len() as f64;
    let mut m = vec![Vec3::new(0.0, 0.0, 1.0); spins];
    let mut mz = 0.0;
    let mut echoes = Vec::new();
    for _ in 0..4 {
        echoes = vec![0.0; flips.len()];
        mz = 0.0;
        for (j, v) in m.iter_mut().enumerate() {
            // crusher phase per half echo spacing, expressed as off-resonance
            let df = 1000.0 / (0.5 * esp) * j as f64 / spins as f64;
            if let Some(ti) = ti {
                *v = free(rf_pulse(*v, 180.0, 0.0), ti, t1, t2, 1.0, 0.0);
            }
            mz += v.z / spins as f64;
            *v = rf_pulse(*v, 90.0, 0.0); // +z to -y
            for (e, &a) in flips.iter().enumerate() {
                *v = free(*v, esp / 2.0, t1, t2, 1.0, df);
                *v = rf_pulse(*v, a, 90.0);
                *v = free(*v, esp / 2.0, t1, t2, 1.0, df);
                echoes[e] -= v.y / spins as f64;
            }
        }
        let mean = m.iter().map(|v| v.z).sum::<f64>() / spins as f64;
        for v in m.iter_mut() {
            let z = if keep_stripes { v.z } else { mean };
            *v = free(Vec3::new(0.0, 0.0, z), tr - train - ti.unwrap_or(0.0), t1, t2, 1.0, 0.0);
        }
    }
    (mz, echoes)
}
