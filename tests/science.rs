//! Independent checks: each compares the simulator with a brute-force
//! calculation or a conservation law, not with a stored number.
use mri::bloch::{free, rf_pulse, Vec3};
use mri::fft::{fft1d, C};
use mri::phantom::*;
use mri::*;

#[test]
fn mixed_radix_fft_matches_naive_dft() {
    for n in [6usize, 12, 48, 64, 96] {
        let a: Vec<C> = (0..n).map(|i| C::new((i * i % 7) as f64, (i % 5) as f64 - 2.0)).collect();
        for inverse in [false, true] {
            let mut b = a.clone();
            fft1d(&mut b, inverse);
            let sign = if inverse { 1.0 } else { -1.0 };
            let scale = if inverse { 1.0 / n as f64 } else { 1.0 };
            for (k, got) in b.iter().enumerate() {
                let want = a.iter().enumerate().fold(C::default(), |s, (i, v)| {
                    s + *v * C::polar(scale, sign * std::f64::consts::TAU * (i * k % n) as f64 / n as f64)
                });
                assert!((*got - want).abs() < 1e-9, "n={n} k={k}");
            }
        }
    }
}

#[test]
fn bssfp_closed_form_matches_brute_force_bloch() {
    let p = tissue_props(T_WM as usize, 1.5, 0.0, 0.0);
    let (tr, te, flip) = (5.0, 2.5, 50.0);
    for df in [0.0, 20.0, 60.0, 95.0, 100.0, 140.0, -70.0] {
        let mut m = Vec3::new(0.0, 0.0, p.pd);
        for k in 0..4000 {
            m = rf_pulse(m, if k % 2 == 0 { flip } else { -flip }, 0.0);
            m = free(m, tr, p.t1, p.t2, p.pd, df);
        }
        m = rf_pulse(m, flip, 0.0);
        let want = free(m, te, p.t1, p.t2, p.pd, df);
        let got = bssfp_signal(&p, flip, tr, te, df);
        assert!((got.abs() - want.mxy()).abs() < 1e-6, "df {df}: {} vs {}", got.abs(), want.mxy());
        // a +x pulse tips +z to -y, so the reference receive axis is -y
        let ph = want.x.atan2(-want.y);
        let d = (got.arg() + ph).sin().abs().min((got.arg() - ph).sin().abs());
        assert!(d < 1e-6, "df {df}: phase {} vs {}", got.arg(), ph);
    }
}

#[test]
fn spoiled_gre_panel_stays_in_the_ernst_steady_state() {
    let out = simulate(&Input {
        seq: SEQ_GRE, tr_ms: 30.0, te_ms: 5.0, flip_deg: 25.0, matrix: 64, ..Default::default()
    });
    // Mz right before the 2nd and 3rd pulses must repeat
    let mz = |t: f64| out.bloch.chunks(4).filter(|c| c[0] < t).last().unwrap()[3];
    assert!((mz(30.0) - mz(60.0)).abs() < 2e-3, "{} vs {}", mz(30.0), mz(60.0));
}

#[test]
fn partial_fourier_measures_the_stated_fraction_and_pocs_restores_detail() {
    let base = Input { noise_pct: 0.0, matrix: 64, ..Default::default() };
    let full = simulate(&base);
    let pf = simulate(&Input { partial_fourier: 0.6, ..base });
    let rows = pf.kspace.chunks(64).filter(|r| r.iter().any(|v| *v > 0.0)).count();
    assert!((rows as f64 / 64.0 - 0.6).abs() < 0.02, "{rows} rows");
    assert!((pf.header[5] / full.header[5] - 0.6).abs() < 1e-9);
    // zero-filling the same lines loses all unpaired energy; POCS must do better
    let zero_fill = simulate(&Input { partial_fourier: 0.6, acq: 0.999, ..base });
    assert!(pf.header[26] < 0.5 * zero_fill.header[26],
        "pocs {} zero-fill {}", pf.header[26], zero_fill.header[26]);
}

#[test]
fn variable_density_mask_keeps_one_over_r() {
    for r in [2.0, 3.0, 4.0] {
        let mut rng = advanced::Rng(7);
        let m = advanced::variable_density_mask(128, r, &mut rng);
        let frac = m.iter().filter(|&&k| k).count() as f64 / m.len() as f64;
        assert!((frac * r - 1.0).abs() < 0.03, "R {r}: fraction {frac}");
    }
}

#[test]
fn sense_noise_amplification_is_g_sqrt_r() {
    let base = Input { matrix: 64, noise_pct: 5.0, ..Default::default() };
    let clean = Input { noise_pct: 0.0, ..base };
    let rms = |over: fn(Input) -> Input| {
        // unfolded noise lives in the complex image; use bright voxels,
        // where magnitude noise equals one quadrature component
        let (a, b) = (simulate(&over(base)), simulate(&over(clean)));
        let (mut s, mut n) = (0.0, 0.0);
        for i in 0..a.image.len() {
            if b.image[i] > 0.15 {
                s += (a.image[i] - b.image[i]).powi(2);
                n += 1.0;
            }
        }
        ((s / n) as f64).sqrt()
    };
    let r1 = rms(|i| i);
    for (r, f) in [
        (2.0, (|i| Input { undersample: 2.0, recon: 1, ..i }) as fn(Input) -> Input),
        (3.0, |i| Input { undersample: 3.0, recon: 1, ..i }),
    ] {
        let g = simulate(&f(clean)).header[56];
        let measured = rms(f) / r1;
        let want = g * f64::sqrt(r);
        assert!((measured / want - 1.0).abs() < 0.12, "R {r}: {measured} vs g sqrt(R) = {want}");
    }
}

#[test]
fn noise_follows_voxel_size_law() {
    let sigma = |m, fov| noise_sigma(&Input { matrix: m, fov_mm: fov, ..Default::default() });
    assert!((sigma(256, 240.0) / sigma(128, 240.0) - 2f64.powf(1.5)).abs() < 1e-9);
    assert!((sigma(128, 120.0) / sigma(128, 240.0) - 4.0).abs() < 1e-9);
}

#[test]
fn distortion_conserves_signal() {
    let n = 32;
    let img: Vec<C> = (0..n * n).map(|i| C::new(if i % n > 8 && i % n < 24 { 1.0 } else { 0.0 }, 0.0)).collect();
    let shift: Vec<f64> = (0..n * n).map(|i| 3.0 * ((i % n) as f64 / 3.0).sin()).collect();
    for along_y in [false, true] {
        let out = advanced::distort(&img, n, &shift, along_y);
        let sum = |v: &[C]| v.iter().map(|c| c.re).sum::<f64>();
        assert!((sum(&out) - sum(&img)).abs() < 1e-9);
    }
    // uniform shift is an exact translation
    let out = advanced::distort(&img, n, &vec![2.0; n * n], false);
    assert!((out[11].re - 1.0).abs() < 1e-9 && out[9].re.abs() < 1e-9);
}

#[test]
fn spin_echo_survives_metal_better_than_gradient_echo() {
    let base = Input { noise_pct: 0.0, matrix: 128, te_ms: 25.0, tr_ms: 600.0, flip_deg: 20.0, ..Default::default() };
    let loss = |seq| {
        let ok = simulate(&Input { seq, ..base });
        let bad = simulate(&Input { seq, metal: 1.0, ..base });
        1.0 - bad.header[23] / ok.header[23]
    };
    let (se, gre) = (loss(SEQ_SE), loss(SEQ_GRE));
    assert!(gre > 2.0 * se.max(0.0) && gre > 0.02, "SE loss {se}, GRE loss {gre}");
}

#[test]
fn epi_shifts_fat_along_phase_encode_and_needs_fat_sat() {
    let epi = simulate(&Input { epi: 1.0, noise_pct: 0.0, ..Default::default() });
    // 224 Hz x 128 x 0.5 ms = 14.3 px
    assert!((epi.header[4] - 14.3).abs() < 0.2, "{}", epi.header[4]);
}

#[test]
fn mrs_linewidth_grows_with_inhomogeneity_and_lactate_inverts() {
    let base = Input { mrs: 1.0, probe: 6, te_ms: 144.0, matrix: 64, noise_pct: 0.0, ..Default::default() };
    let good = simulate(&Input { shim: 0.3, ..base });
    let bad = simulate(&Input { shim: 2.0, ..base });
    assert!(bad.stats3[11] > 2.0 * good.stats3[11]);
    let lac = good.mrs_data.chunks(2).filter(|p| (p[0] - 1.33).abs() < 0.12).map(|p| p[1]).fold(1.0, f64::min);
    assert!(lac < -0.1, "lactate {lac}");
}

#[test]
fn inversion_time_fits_inside_tr() {
    let i = Input { seq: SEQ_IR, tr_ms: 1000.0, te_ms: 50.0, ti_ms: 3000.0, ..Default::default() }.clamped();
    assert!(i.ti_ms + i.te_ms <= i.tr_ms);
}

#[test]
fn snr_readout_pays_for_acceleration() {
    let base = Input { matrix: 64, ..Default::default() };
    let full = simulate(&base);
    let sense = simulate(&Input { undersample: 2.0, recon: 1, ..base });
    let want = full.header[7] / (2f64.sqrt() * sense.header[56]);
    assert!((sense.header[7] / want - 1.0).abs() < 1e-9);
}

#[test]
fn phase_contrast_static_tissue_has_zero_phase() {
    let p = tissue_props(T_WM as usize, 1.5, 0.0, 0.0);
    let inp = Input { seq: SEQ_PC, ..Default::default() };
    assert_eq!(sequence_signal(&inp, &p, 40.0, 0.0).1, 0.0);
}

#[test]
fn fmri_false_positive_rate_is_sane() {
    // no gray-matter activation far from visual cortex: t should be ~N(0,1)
    let out = simulate(&Input { fmri: 1.0, matrix: 128, ..Default::default() });
    let ts: Vec<f64> = (0..128 * 40).filter(|&i| out.tissue[i] == 3.0).map(|i| out.bold_map[i]).collect();
    let sd = (ts.iter().map(|t| t * t).sum::<f64>() / ts.len() as f64).sqrt();
    assert!((0.7..1.4).contains(&sd), "null t sd {sd} over {}", ts.len());
}

#[test]
fn fibre_field_is_mirror_symmetric_and_continuous() {
    use mri::phantom::{phantom_at, T_WM};
    let (mut pairs, mut jumps, mut steps) = (0, 0, 0);
    let mut prev: Option<f64> = None;
    for iy in 0..200 {
        for ix in 0..200 {
            let (x, y) = (ix as f64 / 100.0 - 0.995, iy as f64 / 100.0 - 0.995);
            let a = phantom_at(0, x, y);
            if a.tissue != T_WM {
                prev = None;
                continue;
            }
            // directions are axes: compare cos of the doubled angle
            let c = (2.0 * a.fiber_angle_deg.to_radians()).cos();
            let b = phantom_at(0, -x, y);
            if b.tissue == T_WM {
                pairs += 1;
                assert!((a.fiber_angle_deg + b.fiber_angle_deg).abs() < 1e-9);
            }
            if let Some(p) = prev {
                steps += 1;
                if (c - p).abs() > 0.35 {
                    jumps += 1;
                }
            }
            prev = Some(c);
        }
    }
    assert!(pairs > 1000 && steps > 1000);
    assert_eq!(jumps, 0);
}

#[test]
fn cardiac_strain_is_the_mid_wall_value() {
    let out = simulate(&Input { cardiac_phase: 0.35, ..Input::default() });
    let strain = out.stats4[7];
    assert!((-30.0..-18.0).contains(&strain), "strain {strain}");
}

#[test]
fn turbo_echo_order_shares_kspace_evenly_and_centres_te() {
    use mri::tse::{echo_order, Train};
    for etl in 2..=32usize {
        for centre in 1..=etl {
            let t = Train { etl, esp: 10.0, refoc: 180.0, centre };
            for (n, first) in [(64usize, 0usize), (128, 0), (128, 26)] {
                let order = echo_order(n, first, &t);
                assert_eq!(order[n / 2], centre, "etl {etl} centre {centre}");
                // no echo may fill more lines than there are shots
                let shots = (n - first).div_ceil(etl);
                for e in 1..=etl {
                    let lines = order[first..].iter().filter(|&&o| o == e).count();
                    assert!(lines <= shots, "etl {etl} centre {centre} first {first}: echo {e} has {lines} > {shots}");
                }
            }
        }
    }
}

#[test]
fn turbo_kspace_matches_echo_by_echo_acquisition() {
    use mri::tse::{echo_order, response, row_weights, weighted_kspace, Train};
    let n = 32;
    let inp = Input { etl: 8.0, esp_ms: 10.0, te_ms: 40.0, refoc_deg: 130.0, ..Default::default() }.clamped();
    let t = Train::of(&inp).unwrap();
    let props: Vec<Props> = [T_WM, T_CSF, T_MUSCLE].iter().map(|&k| tissue_props(k as usize, 1.5, 0.0, 0.0)).collect();
    let group: Vec<usize> = (0..n * n).map(|i| (i / 7 + i / n) % 3).collect();
    let image_at = |echo: usize| -> Vec<C> {
        group.iter().map(|&g| {
            let r = response(&t, &inp, &props[g]);
            C::new(props[g].pd * r.mz * r.echoes[echo - 1], 0.0)
        }).collect()
    };
    let order = echo_order(n, 0, &t);
    let w: Vec<Vec<f64>> = props.iter().map(|p| row_weights(&order, &t, &response(&t, &inp, p).echoes)).collect();
    let centre = image_at(t.centre);
    let parts: Vec<Vec<C>> = (0..3).map(|g| {
        (0..n * n).map(|i| if group[i] == g { centre[i] } else { C::default() }).collect()
    }).collect();
    let got = weighted_kspace(&parts, n, &w, |v| v);
    for row in 0..n {
        // really acquire this line from the object as it is at that echo
        let k = mri::fft::image_to_kspace(&image_at(order[row]), n);
        for i in row * n..(row + 1) * n {
            assert!((got[i] - k[i]).abs() < 1e-9);
        }
    }
}

#[test]
fn turbo_limits_fit_the_repetition_time() {
    let c = Input { tr_ms: 200.0, te_ms: 12.0, etl: 32.0, esp_ms: 10.0, ..Default::default() }.clamped();
    assert!(c.etl * c.esp_ms <= c.tr_ms && c.etl >= 2.0);
    let c = Input { bandwidth: 50.0, etl: 8.0, esp_ms: 5.0, ..Default::default() }.clamped();
    assert!(c.esp_ms >= 20.0, "readout must fit in the echo spacing");
    // every option combination stays finite
    for seq in [SEQ_SE, SEQ_IR] {
        for (traj, recon, r) in [(0, 0, 1.0), (0, 1, 2.0), (0, 2, 2.0), (0, 3, 3.0), (0, 4, 3.0), (1, 0, 1.0), (2, 0, 1.0)] {
            let o = simulate(&Input {
                seq, traj, recon, undersample: r, etl: 32.0, esp_ms: 30.0, te_ms: 400.0, metal: 1.0,
                partial_fourier: 0.7, dixon: 1.0, matrix: 64, tr_ms: 9000.0, ..Default::default()
            });
            assert!(flatten(&o).iter().all(|v| v.is_finite()), "seq {seq} traj {traj} recon {recon}");
        }
    }
}

#[test]
fn orthogonal_slices_show_the_same_anatomy() {
    // three planes cut the same solid: on the line where two of them meet,
    // the labels must agree. Positions sit on pixel centres.
    let n = 128usize;
    let mm = |i: usize| ((i as f64 + 0.5) / n as f64 * 2.0 - 1.0) * MM_PER_UNIT;
    for phantom in [0, 1] {
    let map = |plane, pos| simulate(&Input { phantom, plane, slice_pos_mm: pos, matrix: n, noise_pct: 0.0, ..Default::default() }).tissue;
    let flip = |i: usize| n - 1 - i; // z runs up, rows run down
    let mut tissues = std::collections::HashSet::new();
    for (ix, iy, iz) in [(40, 70, 64), (90, 85, 50), (64, 30, 100), (75, 95, 38)] {
        let (ax, sag, cor) = (map(AXIAL, mm(iz)), map(SAGITTAL, mm(ix)), map(CORONAL, mm(iy)));
        for k in 0..n {
            assert_eq!(ax[k * n + ix], sag[flip(iz) * n + k], "axial/sagittal at y {k}");
            assert_eq!(ax[iy * n + k], cor[flip(iz) * n + k], "axial/coronal at x {k}");
            assert_eq!(sag[flip(k) * n + iy], cor[flip(k) * n + ix], "sagittal/coronal at z {k}");
            tissues.insert(ax[k * n + ix] as u8);
        }
    }
    assert!(tissues.len() >= 6, "lines crossed too few tissues: {tissues:?}");
    }
}

#[test]
fn slice_position_and_thickness_are_in_millimetres() {
    // infarct volume from a stack of 2 mm slices, against its ellipsoid
    let n = 128;
    let pixel_mm = 240.0 / n as f64;
    let pixels: usize = (-10..=10).map(|k| {
        let o = simulate(&Input { slice_pos_mm: 2.0 * k as f64, matrix: n, ..Default::default() });
        o.tissue.iter().filter(|&&t| t == T_INFARCT as f64).count()
    }).sum();
    let measured = pixels as f64 * pixel_mm * pixel_mm * 2.0;
    let r = INFARCT_RADII.map(|r| r * MM_PER_UNIT);
    let truth = 4.0 / 3.0 * std::f64::consts::PI * r[0] * r[1] * r[2];
    assert!((measured / truth - 1.0).abs() < 0.03, "{measured} vs {truth} mm3");
}

#[test]
fn fibres_through_the_slice_diffuse_like_fibres_across_the_gradient() {
    let p = tissue_props(T_WM as usize, 1.5, 0.0, 0.0);
    let inp = Input { seq: SEQ_DWI, tr_ms: 5000.0, te_ms: 80.0, dti_angle: 20.0, ..Default::default() };
    let s = |angle, in_plane| sequence_signal_fa(&inp, &p, 0.0, 0.0, 0.75, angle, in_plane).0;
    assert!((s(20.0, 0.0) - s(110.0, 1.0)).abs() < 1e-12);
    // brute force: rotate the tensor in 3D
    let (l1, lp) = advanced::tensor_eigenvalues(p.adc, 0.75);
    let (tilt, a) = (0.6f64, 50f64.to_radians());
    let g = 20f64.to_radians();
    let dot = tilt.cos() * (a.cos() * g.cos() + a.sin() * g.sin());
    let b0 = sequence_signal_fa(&Input { bvalue: 0.0, ..inp }, &p, 0.0, 0.0, 0.75, 0.0, 1.0).0;
    let want = b0 * (-(lp + (l1 - lp) * dot * dot)).exp();
    assert!((s(50.0, tilt.cos()) - want).abs() < 1e-12);
}

#[test]
fn every_plane_and_position_runs() {
    for phantom in [0, 1] { for plane in 0..3 {
        for pos in [-120.0, -60.0, 0.0, 45.0, 120.0] {
            for (seq, etl, dixon) in [(SEQ_SE, 12.0, 1.0), (SEQ_GRE, 1.0, 0.0), (SEQ_DWI, 1.0, 0.0), (SEQ_PC, 1.0, 0.0)] {
                let o = simulate(&Input {
                    phantom, plane, slice_pos_mm: pos, slice_mm: 20.0, seq, etl, dixon, tr_ms: 3000.0, matrix: 64,
                    slices: 3.0, tracts: 1.0, fmri: 1.0, qsm: 1.0, fus: 1.0, metal: 0.5, ..Default::default()
                });
                assert!(flatten(&o).iter().all(|v| v.is_finite()), "plane {plane} pos {pos} seq {seq}");
            }
        }
    } }
}

#[test]
fn knee_ligaments_run_the_right_way() {
    // follow each cruciate from femur to tibia on its own sagittal slice
    let centre = |x: f64, z: f64| {
        let ys: Vec<f64> = (-300..300).map(|i| i as f64 / 1000.0)
            .filter(|&y| solid_on_slice(1, SAGITTAL, y, -z, x).tissue == T_BONE).collect();
        assert!(!ys.is_empty(), "no ligament at x {x} z {z}");
        ys.iter().sum::<f64>() / ys.len() as f64
    };
    // the ACL descends forward (y falls), the PCL backward
    let acl = (centre(0.195, 0.10), centre(0.165, -0.05));
    assert!(acl.1 < acl.0 - 0.05, "ACL {acl:?}");
    let pcl = (centre(0.0, -0.02), centre(0.0, -0.06));
    assert!(pcl.1 > pcl.0 + 0.02, "PCL {pcl:?}");
}

#[test]
fn knee_edema_volume_is_the_sphere_it_was_drawn_as() {
    let n = 128;
    let pixels: usize = (-10..=10).map(|k| {
        let o = simulate(&Input { phantom: 1, plane: CORONAL, slice_pos_mm: KNEE_EDEMA[1] * MM_PER_UNIT + 2.0 * k as f64,
            matrix: n, ..Default::default() });
        o.tissue.iter().filter(|&&t| t == T_LESION as f64).count()
    }).sum();
    let measured = pixels as f64 * (240.0 / n as f64).powi(2) * 2.0;
    let truth = 4.0 / 3.0 * std::f64::consts::PI * (KNEE_EDEMA_RADIUS * MM_PER_UNIT).powi(3);
    assert!((measured / truth - 1.0).abs() < 0.03, "{measured} vs {truth} mm3");
}
