use mri::phantom::*;
use mri::validate::Check;
use mri::*;

#[test]
fn all_validation_anchors_pass() {
    let (report, passed, total) = validate_report();
    assert_eq!(passed, total, "\n{}", report);
}

/// Keeps the anchors honest: a tolerance must be small next to its target,
/// so a result of zero, or one that is 10% off, can never pass.
#[test]
fn anchor_tolerances_are_tight() {
    for a in validate() {
        if let Check::Near { expected, tol } = a.check {
            let limit = if expected == 0.0 { 0.01 } else { 0.05 * expected.abs() };
            assert!(tol > 0.0 && tol <= limit, "{}: {expected} +- {tol}", a.name);
        }
    }
}

#[test]
fn anchor_checks_reject_bad_values() {
    let near = Check::Near { expected: 2.0, tol: 0.1 };
    assert!(near.passes(2.05) && !near.passes(2.2) && !near.passes(0.0));
    assert!(Check::AtLeast(1.5).passes(1.6) && !Check::AtLeast(1.5).passes(1.4));
    assert!(Check::AtMost(0.6).passes(0.5) && !Check::AtMost(0.6).passes(0.7));
    for c in [near, Check::AtLeast(0.0), Check::AtMost(0.0)] {
        assert!(!c.passes(f64::NAN));
    }
}

#[test]
fn t1_weighting_wm_brighter_than_csf() {
    let inp = Input { seq: SEQ_SE, tr_ms: 500.0, te_ms: 15.0, ..Default::default() };
    let out = simulate(&inp);
    assert!(out.header[9] > out.header[11], "WM {} vs CSF {}", out.header[9], out.header[11]);
    assert!(out.header[12] > out.header[9], "fat brightest on T1");
}

#[test]
fn t2_weighting_csf_brightest() {
    let out = simulate(&Input::default());
    assert!(out.header[11] > out.header[10]);
    assert!(out.header[10] > out.header[9]);
}

#[test]
fn flair_nulls_csf_but_not_lesion() {
    let inp = Input { seq: SEQ_IR, tr_ms: 9000.0, ti_ms: 2372.0, te_ms: 120.0, ..Default::default() };
    let out = simulate(&inp);
    assert!(out.header[11] < 0.02, "CSF {}", out.header[11]);
    assert!(out.header[14] > 0.15, "lesion {}", out.header[14]);
}

#[test]
fn dwi_infarct_bright_csf_dark() {
    let inp = Input { seq: SEQ_DWI, tr_ms: 6000.0, te_ms: 90.0, bvalue: 1000.0, fat_sat: 1.0, ..Default::default() };
    let out = simulate(&inp);
    assert!(out.header[52] > 3.0 * out.header[11]);
    assert!(out.header[52] > out.header[9]);
}

#[test]
fn gadolinium_enhances_lesion_on_t1() {
    let base = Input { seq: SEQ_SE, tr_ms: 500.0, te_ms: 15.0, fat_sat: 1.0, ..Default::default() };
    let pre = simulate(&base).header[14];
    let post = simulate(&Input { gd: 1.0, ..base }).header[14];
    assert!(post > pre * 1.5, "pre {} post {}", pre, post);
}

#[test]
fn undersampling_and_motion_create_artifact_energy() {
    let clean = Input { noise_pct: 0.0, ..Default::default() };
    let alias = simulate(&Input { undersample: 2.0, ..clean });
    assert!(alias.header[26] > 0.1, "alias metric {}", alias.header[26]);
    let ghost = simulate(&Input { motion: 0.8, ..clean });
    assert!(ghost.header[25] > 0.1, "ghost metric {}", ghost.header[25]);
}

#[test]
fn centric_partial_acquisition_keeps_contrast() {
    // Centre of k-space first: 25% of lines already gives the right
    // mean brightness, just blurred (relative error moderate, not total).
    let clean = Input { noise_pct: 0.0, ..Default::default() };
    let partial = simulate(&Input { acq: 0.25, ..clean });
    assert!(partial.header[26] > 0.05 && partial.header[26] < 0.9);
    let full = simulate(&clean);
    assert!((partial.header[23] - full.header[23]).abs() < 0.05);
}

#[test]
fn flow_inflow_brightens_blood_on_gre_voids_on_se() {
    let gre = Input { seq: SEQ_GRE, tr_ms: 25.0, te_ms: 4.0, flip_deg: 25.0, ..Default::default() };
    let flowing = simulate(&gre).header[13];
    let still = simulate(&Input { flow: 0.0, ..gre }).header[13];
    assert!(flowing > still * 2.0, "inflow {} vs saturated {}", flowing, still);
    let se = Input { seq: SEQ_SE, tr_ms: 500.0, te_ms: 30.0, ..Default::default() };
    let void = simulate(&se).header[13];
    let still_se = simulate(&Input { flow: 0.0, ..se }).header[13];
    assert!(void < still_se * 0.5, "flow void {} vs still {}", void, still_se);
}

#[test]
fn chemical_shift_grows_with_field() {
    let a = simulate(&Input { b0: 1.5, ..Default::default() }).header[4];
    let b = simulate(&Input { b0: 3.0, ..Default::default() }).header[4];
    assert!((b / a - 2.0).abs() < 0.01);
}

#[test]
fn flatten_layout_lengths() {
    for matrix in [64usize, 128, 256] {
        let out = simulate(&Input { matrix, ..Default::default() });
        let flat = flatten(&out);
        let expect = 64 + 13 * matrix * matrix + 64 + 384 + 64 + 384 + 1024 + 512 + 66 + 48 + 200*64*2 + 200 + 128 + 16 + 400 + 512 + 180 + 240 + 24 + 256 + 180 + 24 + 24*64*64 + 2*96*96;
        assert_eq!(flat.len(), expect, "matrix {}", matrix);
        assert_eq!(flat[0], matrix as f64);
    }
}

#[test]
fn all_phantoms_and_sequences_run() {
    for phantom in 0..4 {
        for seq in 0..6 {
            let inp = Input {
                phantom, seq, matrix: 64,
                tr_ms: if seq == SEQ_BSSFP { 4.0 } else { 2000.0 },
                te_ms: if seq == SEQ_BSSFP { 2.0 } else { 50.0 },
                ..Default::default()
            };
            let out = simulate(&inp);
            assert!(out.header[24] > 0.0, "phantom {} seq {}", phantom, seq);
            assert!(out.image.iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn tissue_table_matches_base_at_1p5t() {
    let p = tissue_props(T_WM as usize, 1.5, 0.0, 0.0);
    assert!((p.t1 - 850.0).abs() < 1e-9);
    assert!((p.adc - 0.80).abs() < 1e-9);
}

#[test]
fn sense_unaliases_and_gfactor_above_one() {
    let base = Input { noise_pct: 0.0, matrix: 64, undersample: 3.0, ..Default::default() };
    let zf = simulate(&base);
    let sense = simulate(&Input { recon: 1, ..base });
    assert!(sense.header[26] < zf.header[26] * 0.2);
    assert!(sense.header[56] >= 1.0);
}

#[test]
fn radial_motion_more_robust_than_cartesian() {
    let base = Input { seq: SEQ_GRE, tr_ms: 500.0, te_ms: 20.0, flip_deg: 25.0,
        noise_pct: 0.0, matrix: 64, motion: 0.8, ..Default::default() };
    let cart = simulate(&base);
    let radial = simulate(&Input { traj: 1, ..base });
    // cartesian ghost metric vs radial streak/blur metric
    assert!(radial.header[26] < cart.header[25],
        "radial {} vs cartesian ghost {}", radial.header[26], cart.header[25]);
}

#[test]
fn dti_direction_changes_wm_signal() {
    let base = Input { seq: SEQ_DWI, tr_ms: 6000.0, te_ms: 90.0, bvalue: 1000.0,
        fat_sat: 1.0, noise_pct: 0.0, matrix: 64, ..Default::default() };
    let along = simulate(&Input { dti_angle: 0.0, ..base });
    let across = simulate(&Input { dti_angle: 90.0, ..base });
    assert!((along.header[23] - across.header[23]).abs() > 0.002);
    assert!(along.header[60] > 0.7); // mean WM FA
}

#[test]
fn epi_and_dixon_and_mapping_run() {
    let epi = simulate(&Input { epi: 1.0, matrix: 64, ..Default::default() });
    assert!(epi.header[62] > 5.0);
    let dixon = simulate(&Input { dixon: 1.0, matrix: 64, ..Default::default() });
    assert!(dixon.header[63] < 20.0, "dixon err {}", dixon.header[63]);
    assert!(dixon.fat_img.iter().sum::<f64>() > 0.0);
    let fit = simulate(&Input { map_mode: 1, noise_pct: 0.0, matrix: 64, ..Default::default() });
    assert!(fit.header[59] < 1.0);
    let fit_noisy = simulate(&Input { map_mode: 1, noise_pct: 8.0, matrix: 64, ..Default::default() });
    assert!(fit_noisy.header[59] > fit.header[59]);
}

#[test]
fn grappa_and_cs_unalias() {
    let base = Input { noise_pct: 0.0, matrix: 64, ..Default::default() };
    let grappa = simulate(&Input { undersample: 3.0, recon: 2, ..base });
    assert!(grappa.header[26] < 0.08, "grappa alias {}", grappa.header[26]);
    let cs = simulate(&Input { undersample: 4.0, recon: 3, ..base });
    let zf = simulate(&Input { undersample: 4.0, ..base });
    assert!(cs.header[26] < zf.header[26], "cs {} zf {}", cs.header[26], zf.header[26]);
}

#[test]
fn tractography_and_slice_effects() {
    let out = simulate(&Input { matrix: 128, ..Default::default() });
    assert!(out.stats2[3] > 20.0, "tracts {}", out.stats2[3]);
    assert!(out.stats2[4] > 8.0);
    let gap0 = simulate(&Input { slices: 12.0, gap_pct: 0.0, matrix: 64, ..Default::default() });
    let gap100 = simulate(&Input { slices: 12.0, gap_pct: 100.0, matrix: 64, ..Default::default() });
    assert!(gap0.stats2[5] > gap100.stats2[5]);
    assert!(gap0.header[23] < gap100.header[23]); // crosstalk saturation
    let slab = simulate(&Input { slice_mode: 1, slices: 16.0, matrix: 64, ..Default::default() });
    assert!((slab.stats2[6] - 4.0).abs() < 0.01); // sqrt(16) SNR factor
}

#[test]
fn v04_features_run() {
    let base = Input { noise_pct: 0.0, matrix: 64, ..Default::default() };
    let mrf = simulate(&Input { mrf: 1.0, ..base });
    assert!(mrf.stats3[4] > 0.95);
    let mrs = simulate(&Input { mrs: 1.0, probe: 6, te_ms: 144.0, ..base });
    assert!(mrs.stats3[9] < 0.0); // lactate inverted at TE 144
    assert!(mrs.stats3[10] > 3.0);
    let pnp = simulate(&Input { undersample: 4.0, recon: 4, ..base });
    let zf = simulate(&Input { undersample: 4.0, ..base });
    assert!(pnp.header[26] < zf.header[26]);
    let perf = simulate(&Input { perf: 1, ..base });
    assert!(perf.stats3[15] > perf.stats3[16]);
    let bold = simulate(&Input { fmri: 1.0, matrix: 128, ..base });
    assert!(bold.stats3[21] > 3.0);
    let cross = simulate(&Input { tracts: 1.0, crossing: 1.0, matrix: 128, ..base });
    assert!(cross.stats2[3] > 20.0);
}

#[test]
fn v05_features_run() {
    let base = Input { noise_pct: 0.0, matrix: 128, ..Default::default() };
    let qsm = simulate(&Input { qsm: 1.0, ..base });
    assert!(qsm.stats4[1] > 50.0 && qsm.stats4[2] < -50.0);
    let card = simulate(&Input { cardiac_phase: 0.35, ..base });
    assert!(card.stats4[4] > 45.0 && card.stats4[4] < 80.0);
    let cest = simulate(&Input { cest: 1.0, probe: 6, ..base });
    assert!(cest.stats4[9] > 1.5); // exact value: CEST anchors in validate.rs
    let c13 = simulate(&Input { c13: 1.0, probe: 6, ..base });
    assert!(c13.stats4[16] > 0.2);
    let fus = simulate(&Input { fus: 1.0, ..base });
    assert!(fus.stats4[20] > 240.0);
}

#[test]
fn epg_matches_isochromat_ensemble_and_toggle_works() {
    assert!(mri::advanced2::epg_vs_ensemble_rms() < 0.01);
    let base = Input { noise_pct: 0.0, matrix: 64, ..Default::default() };
    for model in [0.0, 1.0] {
        let r = simulate(&Input { mrf: 1.0, mrf_model: model, ..base });
        assert!(r.stats3[4] > 0.98, "model {model} corr {}", r.stats3[4]);
        assert!((r.stats3[0] / r.stats3[2] - 1.0).abs() < 0.12);
    }
}

#[test]
fn cest_bloch_mcconnell_and_toggle() {
    let base = Input { noise_pct: 0.0, matrix: 64, ..Default::default() };
    let bm3 = simulate(&Input { cest: 1.0, probe: 6, b0: 3.0, ..base });
    let bm15 = simulate(&Input { cest: 1.0, probe: 6, b0: 1.5, ..base });
    assert!(bm3.stats4[9] > bm15.stats4[9] + 1.0);
    let simple = simulate(&Input { cest: 1.0, probe: 6, cest_model: 0.0, ..base });
    assert!(simple.stats4[9] > 1.0);
}

#[test]
fn volume_stack_varies_through_plane() {
    let out = simulate(&Input { slices: 9.0, noise_pct: 0.0, matrix: 64,
        ..Default::default() });
    assert_eq!(out.stats4[23], 9.0);
    let mean = |k: usize| out.volume[k * 4096..(k + 1) * 4096].iter().sum::<f64>();
    // slices are 6 mm apart; the ones at +-24 mm show different anatomy
    assert!((mean(0) / mean(8) - 1.0).abs() > 0.02);
    // the abdomen is one picture that shrinks toward the ends
    let abdomen = simulate(&Input { slices: 9.0, noise_pct: 0.0, matrix: 64, phantom: 3, ..Default::default() });
    let mean = |k: usize| abdomen.volume[k * 4096..(k + 1) * 4096].iter().sum::<f64>();
    assert!(mean(4) > mean(0) * 1.1);
    let single = simulate(&Input { noise_pct: 0.0, matrix: 64, ..Default::default() });
    assert_eq!(single.stats4[23], 0.0);
}
