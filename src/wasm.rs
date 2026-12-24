//! Hand-written WASM exports: zero imports, no wasm-bindgen.
//! The browser calls `mri_sim(...)` with 54 f64 parameters (order below),
//! then reads `mri_len()` f64 values from the returned pointer
//! (layout: see `flatten` in lib.rs / README).

use crate::{flatten, simulate, Input};

// 256x256: 64 + 4*65536 + curves/bloch/table ~ 264k f64
static mut BUFFER: [f64; 1_050_000] = [0.0; 1_050_000];
static mut LEN: usize = 0;

/// # Safety
/// Single-threaded WASM; returned pointer valid until the next call.
#[no_mangle]
pub extern "C" fn mri_sim(
    seq: f64, tr: f64, te: f64, ti: f64, flip: f64, b0: f64, bvalue: f64,
    matrix: f64, undersample: f64, motion: f64, noise: f64, chem: f64,
    metal: f64, flow: f64, gd: f64, partial_fourier: f64, fat_sat: f64,
    bandwidth: f64, phantom: f64, venc: f64, nex: f64, fov: f64,
    shim: f64, kkeep: f64, acq: f64, probe: f64,
    traj: f64, recon: f64, dti_angle: f64, epi: f64, dixon: f64, map_mode: f64,
    tracts: f64, slice_mode: f64, slices: f64, gap_pct: f64,
    mrf: f64, mrs: f64, crossing: f64, perf: f64, fmri: f64,
    qsm: f64, cardiac_phase: f64, cest: f64, c13: f64, fus: f64,
    mrf_model: f64, cest_model: f64,
    etl: f64, esp: f64, refoc: f64,
    plane: f64, pos: f64, thk: f64,
) -> *const f64 {
    let input = Input {
        seq: seq as usize,
        tr_ms: tr,
        te_ms: te,
        ti_ms: ti,
        flip_deg: flip,
        b0,
        bvalue,
        matrix: matrix as usize,
        undersample,
        motion,
        noise_pct: noise,
        chem,
        metal,
        flow,
        gd,
        partial_fourier,
        fat_sat,
        bandwidth,
        phantom: phantom as usize,
        venc,
        nex,
        fov_mm: fov,
        shim,
        kkeep,
        acq,
        probe: probe as usize,
        traj: traj as usize,
        recon: recon as usize,
        dti_angle,
        epi,
        dixon,
        map_mode: map_mode as usize,
        tracts,
        slice_mode: slice_mode as usize,
        slices,
        gap_pct,
        mrf,
        mrs,
        crossing,
        perf: perf as usize,
        fmri,
        qsm,
        cardiac_phase,
        cest,
        c13,
        fus,
        mrf_model,
        cest_model,
        etl,
        esp_ms: esp,
        refoc_deg: refoc,
        plane: plane as usize,
        slice_pos_mm: pos,
        slice_mm: thk,
        slice_z: 0.0,
        in_volume: false,
    };
    let flat = flatten(&simulate(&input));
    unsafe {
        let buf = std::ptr::addr_of_mut!(BUFFER);
        let n = flat.len().min((*buf).len());
        std::ptr::copy_nonoverlapping(flat.as_ptr(), (*buf).as_mut_ptr(), n);
        *std::ptr::addr_of_mut!(LEN) = n;
        (*buf).as_ptr()
    }
}

#[no_mangle]
pub extern "C" fn mri_len() -> usize {
    unsafe { *std::ptr::addr_of!(LEN) }
}
