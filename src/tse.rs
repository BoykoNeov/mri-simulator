//! Turbo (fast) spin echo: one 90 degree excitation followed by a train of
//! refocusing pulses, each echo filling a different band of k-space.
//!
//! Echo amplitudes come from extended phase graphs (EPG) under the CPMG
//! phase condition, so refocusing pulses below 180 degrees mix spin and
//! stimulated echoes. The echo that lands on the centre of k-space sets the
//! contrast (effective TE); the others filter the outer lines tissue by
//! tissue, which is where T2 blurring comes from.

use crate::fft::{self, C};
use crate::{Input, Props, SEQ_IR, SEQ_SE};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Clone, Copy, Debug)]
pub struct Train {
    /// echoes per excitation (>= 2)
    pub etl: usize,
    /// echo spacing, ms
    pub esp: f64,
    /// refocusing flip angle, degrees
    pub refoc: f64,
    /// echo on the centre of k-space, 1-based
    pub centre: usize,
}

impl Train {
    /// The echo train of a protocol; None for a conventional spin echo
    /// (one echo per TR), EPI readouts and the other sequences.
    pub fn of(inp: &Input) -> Option<Train> {
        if !(inp.seq == SEQ_SE || inp.seq == SEQ_IR) || inp.etl < 1.5 || inp.epi > 0.5 {
            return None;
        }
        let etl = inp.etl.round() as usize;
        let centre = ((inp.te_ms / inp.esp_ms).round() as usize).clamp(1, etl);
        Some(Train { etl, esp: inp.esp_ms, refoc: inp.refoc_deg, centre })
    }

    pub fn te_eff(&self) -> f64 {
        self.centre as f64 * self.esp
    }

    pub fn duration(&self) -> f64 {
        self.etl as f64 * self.esp
    }

    /// Flip of refocusing pulse k (0-based). The first one is halfway to 180,
    /// the usual preparation that settles the train quickly.
    pub fn flip(&self, k: usize) -> f64 {
        if k == 0 { 90.0 + self.refoc / 2.0 } else { self.refoc }
    }

    /// Echo amplitudes for unit magnetisation tipped by the 90, and the mean
    /// Mz (units of M0) left at the end of the train.
    ///
    /// Real-valued EPG, one state shift per half echo spacing. The tipped
    /// magnetisation occupies odd orders at the pulses and returns to order 0
    /// at the echoes. Magnetisation regrown during the train is excited by
    /// refocusing pulses below 180 too, but occupies the even orders: it never
    /// reaches an echo centre, yet it does feed back into the mean Mz. The two
    /// never mix, so one pass gives echoes independent of the regrowth and an
    /// Mz independent of what was tipped.
    pub fn run(&self, p: &Props) -> (Vec<f64>, f64) {
        let n = self.etl;
        let e1 = (-0.5 * self.esp / p.t1).exp();
        let e2 = (-0.5 * self.esp / p.t2).exp();
        // f = F+, g = F- (conjugate side), z = Z, indexed by order. At order 0
        // the two sides are the same magnetisation: equal for the tipped part
        // (order 0 at the echoes), opposite for the regrown part (order 0 at
        // the pulses), which is excited 90 degrees out of phase with it.
        let size = 2 * n + 3;
        let (mut f, mut g, mut z) = (vec![0.0; size], vec![0.0; size], vec![0.0; size]);
        f[0] = 1.0;
        g[0] = 1.0;
        let mut top = 0; // highest order that is populated and can still return
        let half = |f: &mut [f64], g: &mut [f64], z: &mut [f64], top: usize, sign: f64| {
            for k in (0..=top).rev() {
                f[k + 1] = f[k] * e2;
                z[k] *= e1;
            }
            z[0] += 1.0 - e1;
            for k in 0..=top {
                g[k] = g[k + 1] * e2;
            }
            g[top + 1] = 0.0;
            f[0] = sign * g[0];
        };
        let mut out = Vec::with_capacity(n);
        for pulse in 0..n {
            half(&mut f, &mut g, &mut z, top, -1.0);
            top += 1;
            let a = self.flip(pulse).to_radians();
            let (s, c) = a.sin_cos();
            let (c2, s2) = (0.5 * (1.0 + c), 0.5 * (1.0 - c));
            for k in 0..=top {
                let (fk, gk, zk) = (f[k], g[k], z[k]);
                f[k] = c2 * fk + s2 * gk + s * zk;
                g[k] = s2 * fk + c2 * gk - s * zk;
                z[k] = 0.5 * s * (gk - fk) + c * zk;
            }
            half(&mut f, &mut g, &mut z, top, 1.0);
            top += 1;
            out.push(f[0]);
            top = top.min(2 * (n - pulse - 1) + 1);
        }
        (out, z[0])
    }

    /// Longitudinal magnetisation (units of M0) just before the 90, in the
    /// steady state. The 90 empties Mz every TR, so what the train leaves
    /// (`mz_end`) does not depend on the previous TR; it then recovers until
    /// the next excitation, with the inversion TI before it for IR.
    pub fn mz_before_90(&self, inp: &Input, p: &Props, mz_end: f64) -> f64 {
        let recover = |z: f64, dt: f64| 1.0 - (1.0 - z) * (-dt.max(0.0) / p.t1).exp();
        let gap = inp.tr_ms - self.duration();
        if inp.seq == SEQ_IR {
            recover(-recover(mz_end, gap - inp.ti_ms), inp.ti_ms)
        } else {
            recover(mz_end, gap)
        }
    }

    /// Inversion time that nulls a tissue, from `mz_before_90` = 0.
    pub fn null_ti(&self, tr: f64, p: &Props) -> f64 {
        let left = 1.0 - self.run(p).1;
        p.t1 * (2.0 / (1.0 + left * (-(tr - self.duration()).max(0.0) / p.t1).exp())).ln()
    }

    /// Signed signal per unit PD at a freely chosen echo time: what an echo
    /// at `te` would give if the train were long enough. For contrast curves.
    pub fn te_curve(&self, inp: &Input, p: &Props, tes: &[f64]) -> Vec<f64> {
        let mz = self.mz_before_90(inp, p, self.run(p).1);
        let longest = tes.iter().cloned().fold(0.0, f64::max);
        let etl = ((longest / self.esp).ceil() as usize + 1).max(self.etl);
        let echoes = Train { etl, ..*self }.run(p).0;
        let at = |k: usize| if k == 0 { 1.0 } else { echoes[k - 1].max(1e-300) };
        tes.iter()
            .map(|te| {
                let x = te / self.esp;
                let k = x.floor() as usize;
                let w = x - k as f64;
                mz * at(k).powf(1.0 - w) * at(k + 1).powf(w)
            })
            .collect()
    }
}

/// Steady-state Mz before the 90 and the echo amplitudes for one tissue.
pub struct Response {
    pub mz: f64,
    pub echoes: Vec<f64>,
}

/// `Response` with a memo: an image has thousands of voxels but only a
/// handful of distinct relaxation times.
pub fn response(t: &Train, inp: &Input, p: &Props) -> Rc<Response> {
    thread_local! {
        static MEMO: RefCell<HashMap<[u64; 7], Rc<Response>>> = RefCell::new(HashMap::new());
        // neighbouring voxels are mostly the same tissue
        static LAST: RefCell<Option<([u64; 7], Rc<Response>)>> = const { RefCell::new(None) };
    }
    let ti = if inp.seq == SEQ_IR { inp.ti_ms } else { -1.0 };
    let key = [p.t1, p.t2, inp.tr_ms, ti, t.esp, t.refoc, t.etl as f64].map(f64::to_bits);
    if let Some(hit) = LAST.with(|l| l.borrow().as_ref().filter(|l| l.0 == key).map(|l| l.1.clone())) {
        return hit;
    }
    let found = MEMO.with(|m| {
        let mut m = m.borrow_mut();
        if m.len() > 2000 {
            m.clear();
        }
        m.entry(key)
            .or_insert_with(|| {
                let (echoes, mz_end) = t.run(p);
                Rc::new(Response { mz: t.mz_before_90(inp, p, mz_end), echoes })
            })
            .clone()
    });
    LAST.with(|l| *l.borrow_mut() = Some((key, found.clone())));
    found
}

/// Which echo (1-based) fills each phase-encode row. `first` is the first row
/// measured (partial Fourier skips the ones before it).
///
/// Every order puts the chosen echo on the centre and must jump somewhere
/// between the last and first echoes; the jump causes ringing, so it belongs
/// far out. Two standard orders are considered and the better one is used:
/// linear (echo number rises along ky, wrapping at the edge) and centric
/// (|ky| walks through the longer side of the train first).
pub fn echo_order(n: usize, first: usize, t: &Train) -> Vec<usize> {
    let (etl, c) = (t.etl, t.centre);
    let (before, after) = (c - 1, etl - c);
    let m = n - first;
    let mid = n / 2;
    let mut order = vec![0usize; n];
    let linear_jump = before.min(after) as f64 + 0.5;
    let centric_jump = (1 + before.max(after)) as f64 / 2.0;
    if linear_jump >= centric_jump {
        for (row, e) in order.iter_mut().enumerate().skip(first) {
            let band = ((row as f64 - mid as f64) * etl as f64 / m as f64 + 0.5).floor() as i64;
            *e = (c as i64 - 1 + band).rem_euclid(etl as i64) as usize + 1;
        }
    } else {
        let down = (1..c).rev();
        let up = c + 1..=etl;
        let mut path = vec![c];
        if before > after {
            path.extend(down.chain(up));
        } else {
            path.extend(up.chain(down));
        }
        let mut rows: Vec<usize> = (first..n).collect();
        rows.sort_by_key(|&r| (r.abs_diff(mid), r));
        for (rank, r) in rows.into_iter().enumerate() {
            order[r] = path[rank * etl / m];
        }
    }
    // unmeasured rows: conjugate partner, only used for the clean reference
    for r in 0..first {
        order[r] = order[(n - r).min(n - 1)];
    }
    order
}

/// Relative weight of every row for one tissue: 1 on the centre.
pub fn row_weights(order: &[usize], t: &Train, echoes: &[f64]) -> Vec<f64> {
    let c = echoes[t.centre - 1];
    if c < 1e-12 {
        return vec![1.0; order.len()]; // no signal at the centre echo
    }
    order.iter().map(|&e| echoes[e - 1] / c).collect()
}

/// k-space of an image given as one part per tissue group, each with its own
/// weighting of the phase-encode rows. `prepare` applies any linear step
/// (distortion) to a part before the transform.
pub fn weighted_kspace(
    parts: &[Vec<C>],
    n: usize,
    weights: &[Vec<f64>],
    prepare: impl Fn(Vec<C>) -> Vec<C>,
) -> Vec<C> {
    let mut sum = vec![C::default(); n * n];
    for (part, w) in parts.iter().zip(weights) {
        if part.iter().all(|v| v.re == 0.0 && v.im == 0.0) {
            continue;
        }
        let k = fft::image_to_kspace(&prepare(part.clone()), n);
        for (i, v) in k.into_iter().enumerate() {
            sum[i] = sum[i] + v * w[i / n];
        }
    }
    sum
}

/// Full width at half maximum of the phase-encode point spread function,
/// in pixels (1.21 for uniform weights).
pub fn psf_fwhm_px(weights: &[f64]) -> f64 {
    let n = weights.len() as f64;
    let at = |x: f64| {
        weights.iter().enumerate().fold(C::default(), |s, (i, &w)| {
            s + C::polar(w, std::f64::consts::TAU * (i as f64 - n / 2.0) * x / n)
        }).abs()
    };
    let peak = at(0.0);
    let (mut lo, step) = (0.0, 0.05);
    while lo < n / 2.0 && at(lo + step) > 0.5 * peak {
        lo += step;
    }
    let (a, b) = (at(lo), at(lo + step));
    2.0 * (lo + step * (a - 0.5 * peak) / (a - b).max(1e-12))
}

/// Fat T2 without J-modulation, ms. ILLUSTRATIVE, not a measurement: the
/// mechanism is established, but no source with fat T2 against echo spacing
/// was found, so this only sets a plausible size for the effect.
const FAT_T2_DECOUPLED: f64 = 130.0;
const FAT_J_HZ: f64 = 7.0;

/// Apparent fat T2 in a train. J-coupling dephases fat between refocusing
/// pulses, which shortens the T2 seen by a conventional spin echo (the table
/// value). Closely spaced pulses leave it no time to act, so fat stays bright.
pub fn fat_train_t2(t2_spin_echo: f64, esp: f64) -> f64 {
    let x = std::f64::consts::TAU * FAT_J_HZ * esp / 1000.0;
    let coupled = 1.0 - x.sin() / x;
    let long = FAT_T2_DECOUPLED.max(t2_spin_echo);
    1.0 / (1.0 / long + coupled * (1.0 / t2_spin_echo - 1.0 / long))
}
