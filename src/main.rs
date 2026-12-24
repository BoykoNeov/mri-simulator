//! CLI: `mri validate`, `mri presets`, `mri sim <preset>`, `mri tissues`.

use mri::phantom::{TISSUE_BASE, TISSUE_NAMES};
use mri::{simulate, tissue_props, validate_report, Input, SEQ_BSSFP, SEQ_DWI, SEQ_GRE, SEQ_IR, SEQ_NAMES, SEQ_PC, SEQ_SE};

fn presets() -> Vec<(&'static str, Input)> {
    let d = Input::default();
    vec![
        ("t1-se", Input { seq: SEQ_SE, tr_ms: 500.0, te_ms: 12.0, etl: 3.0, esp_ms: 12.0, ..d }),
        ("t2-se", Input { seq: SEQ_SE, tr_ms: 4000.0, te_ms: 100.0, etl: 12.0, ..d }),
        ("t2-conventional", Input { seq: SEQ_SE, tr_ms: 4000.0, te_ms: 100.0, ..d }),
        ("tse-blur", Input { seq: SEQ_SE, tr_ms: 3000.0, te_ms: 10.0, etl: 24.0, ..d }),
        ("pd-se", Input { seq: SEQ_SE, tr_ms: 3000.0, te_ms: 20.0, etl: 6.0, ..d }),
        ("flair", Input { seq: SEQ_IR, tr_ms: 9000.0, ti_ms: 2500.0, te_ms: 120.0, etl: 16.0, ..d }),
        ("stir", Input { seq: SEQ_IR, tr_ms: 4000.0, ti_ms: 180.0, te_ms: 60.0, etl: 12.0, ..d }),
        ("gre-t2star", Input { seq: SEQ_GRE, tr_ms: 600.0, te_ms: 25.0, flip_deg: 20.0, ..d }),
        ("tof", Input { seq: SEQ_GRE, tr_ms: 25.0, te_ms: 4.0, flip_deg: 25.0, ..d }),
        ("dwi-b1000", Input { seq: SEQ_DWI, tr_ms: 6000.0, te_ms: 90.0, bvalue: 1000.0, fat_sat: 1.0, ..d }),
        ("bssfp", Input { seq: SEQ_BSSFP, tr_ms: 4.0, te_ms: 2.0, flip_deg: 60.0, ..d }),
        ("phase-contrast", Input { seq: SEQ_PC, tr_ms: 30.0, te_ms: 6.0, flip_deg: 20.0, venc: 80.0, ..d }),
        ("post-gd", Input { seq: SEQ_SE, tr_ms: 500.0, te_ms: 12.0, etl: 3.0, esp_ms: 12.0, gd: 1.0, fat_sat: 1.0, ..d }),
        ("radial", Input { seq: SEQ_GRE, tr_ms: 500.0, te_ms: 20.0, flip_deg: 25.0, traj: 1, motion: 0.6, ..d }),
        ("spiral", Input { seq: SEQ_GRE, tr_ms: 500.0, te_ms: 20.0, flip_deg: 25.0, traj: 2, ..d }),
        ("sense-r3", Input { seq: SEQ_SE, tr_ms: 4000.0, te_ms: 100.0, undersample: 3.0, recon: 1, etl: 12.0, ..d }),
        ("dti", Input { seq: SEQ_DWI, tr_ms: 6000.0, te_ms: 90.0, bvalue: 1000.0, fat_sat: 1.0, dti_angle: 45.0, ..d }),
        ("epi", Input { seq: SEQ_DWI, tr_ms: 6000.0, te_ms: 90.0, bvalue: 1000.0, fat_sat: 1.0, epi: 1.0, ..d }),
        ("dixon", Input { seq: SEQ_GRE, tr_ms: 500.0, te_ms: 15.0, flip_deg: 20.0, dixon: 1.0, ..d }),
        ("t2-map", Input { seq: SEQ_SE, tr_ms: 4000.0, te_ms: 100.0, map_mode: 1, ..d }),
        ("grappa-r3", Input { seq: SEQ_SE, tr_ms: 4000.0, te_ms: 100.0, undersample: 3.0, recon: 2, etl: 12.0, ..d }),
        ("cs-r4", Input { seq: SEQ_SE, tr_ms: 4000.0, te_ms: 100.0, undersample: 4.0, recon: 3, etl: 12.0, ..d }),
        ("tractography", Input { seq: SEQ_DWI, tr_ms: 6000.0, te_ms: 90.0, bvalue: 1000.0, fat_sat: 1.0, tracts: 1.0, ..d }),
        ("slab-3d", Input { seq: SEQ_GRE, tr_ms: 30.0, te_ms: 5.0, flip_deg: 15.0, slice_mode: 1, slices: 16.0, ..d }),
        ("mrf", Input { mrf: 1.0, ..d }),
        ("mrs-tumor", Input { mrs: 1.0, te_ms: 144.0, probe: 6, ..d }),
        ("crossing", Input { seq: SEQ_DWI, tr_ms: 6000.0, te_ms: 90.0, bvalue: 1000.0, fat_sat: 1.0, tracts: 1.0, crossing: 1.0, ..d }),
        ("pnp-r4", Input { seq: SEQ_SE, tr_ms: 4000.0, te_ms: 100.0, undersample: 4.0, recon: 4, etl: 12.0, ..d }),
        ("dce", Input { perf: 2, probe: 6, ..d }),
        ("fmri", Input { fmri: 1.0, epi: 1.0, ..d }),
        ("qsm", Input { seq: SEQ_GRE, tr_ms: 500.0, te_ms: 20.0, flip_deg: 20.0, qsm: 1.0, ..d }),
        ("cardiac", Input { cardiac_phase: 0.35, ..d }),
        ("cest", Input { cest: 1.0, probe: 6, ..d }),
        ("lowfield", Input { b0: 0.55, ..d }),
        ("c13", Input { c13: 1.0, probe: 6, ..d }),
        ("fus", Input { fus: 1.0, ..d }),
        ("artifacts", Input { seq: SEQ_GRE, tr_ms: 500.0, te_ms: 20.0, flip_deg: 25.0, b0: 3.0, motion: 0.7, metal: 0.8, undersample: 2.0, noise_pct: 3.0, ..d }),
    ]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    match cmd {
        "validate" => {
            let (report, passed, total) = validate_report();
            print!("{}", report);
            println!("{}/{} anchors pass", passed, total);
            if passed != total {
                std::process::exit(1);
            }
        }
        "presets" => {
            for (name, inp) in presets() {
                println!("{:<16} {} TR={:.0} TE={:.0} TI={:.0} flip={:.0} B0={:.2} b={:.0}",
                    name, SEQ_NAMES[inp.seq], inp.tr_ms, inp.te_ms, inp.ti_ms,
                    inp.flip_deg, inp.b0, inp.bvalue);
            }
        }
        "sim" => {
            let name = args.get(2).map(|s| s.as_str()).unwrap_or("t2-se");
            let inp = presets().into_iter().find(|(n, _)| *n == name)
                .map(|(_, i)| i).unwrap_or_default();
            let out = simulate(&inp);
            let h = &out.header;
            println!("preset {} ({})", name, SEQ_NAMES[inp.seq]);
            println!("Larmor {:.2} MHz | chem shift {:.0} Hz = {:.2} px | scan {:.1} s | voxel {:.2} mm",
                h[2], h[3], h[4], h[5], h[6]);
            println!("SNR(WM) {:.1} | CNR WM-GM {:.1} | CNR lesion-WM {:.1} | Ernst {:.1} deg | SAR proxy {:.2}",
                h[7], h[8], h[54], h[15], h[18]);
            println!("signals: WM {:.3} GM {:.3} CSF {:.3} fat {:.3} blood {:.3} lesion {:.3} infarct {:.3} muscle {:.3} bone {:.4}",
                h[9], h[10], h[11], h[12], h[13], h[14], h[52], h[51], h[53]);
            println!("image mean {:.4} max {:.3} | ghost metric {:.3} | alias metric {:.3}",
                h[23], h[24], h[25], h[26]);
            println!("g-factor {:.2} | fit {:.2} (true {:.2}, err {:.1}%) | mean WM FA {:.2} | traj samples {:.0} | EPI ghost {:.1}% | Dixon err {:.1}%",
                h[56], h[57], h[58], h[59], h[60], h[61], h[62], h[63]);
            let s2 = &out.stats2;
            println!("GRAPPA kernel err {:.2}% | CS iters {:.0} lambda {:.4} | tracts {:.0} mean {:.0}px | crosstalk {:.1}% | SNR factor {:.2} | slice FWHM {:.2} | packages {:.0}",
                s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], s2[6], s2[7], s2[9]);
            println!("echo train {:.0} x {:.1} ms | effective TE {:.0} ms (echo {:.0}) | WM blur x{:.2}",
                s2[11], s2[15], s2[12], s2[13], s2[14]);
            let s3 = &out.stats3;
            println!("MRF T1 {:.0}/{:.0} T2 {:.0}/{:.0} corr {:.3} | MRS Cho/NAA {:.2} Lac {:.2} | PnP iters {:.0} | CBF GM {:.0} WM {:.0} | Ktrans {:.3}/{:.3} | fMRI t {:.1} act {:.0}",
                s3[0], s3[2], s3[1], s3[3], s3[4], s3[10], s3[9], s3[13], s3[15], s3[16], s3[18], s3[17], s3[21], s3[22]);
            let s4 = &out.stats4;
            println!("QSM WM {:.0} iron {:.0} calc {:.0} ppb | EF {:.0}% EDV {:.0} ESV {:.0} | MTRasym {:.1}% | SNRrel {:.2} timex{:.1} | 13C AUC {:.2} kPL {:.3} | FUS {:.0}C CEM43 {:.0}",
                s4[0], s4[1], s4[2], s4[4], s4[5], s4[6], s4[9], s4[12], s4[13], s4[16], s4[17], s4[19], s4[20]);
            // ASCII thumbnail 48x24
            let n = h[0] as usize;
            let chars = " .:-=+*#%@";
            for ty in 0..24 {
                let mut line = String::new();
                for tx in 0..48 {
                    let v = out.image[(ty * n / 24) * n + tx * n / 48];
                    let c = (v / h[24].max(1e-9) * (chars.len() - 1) as f64) as usize;
                    line.push(chars.chars().nth(c.min(chars.len() - 1)).unwrap());
                }
                println!("{}", line);
            }
        }
        "tissues" => {
            let b0: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1.5);
            println!("tissue properties at {:.2} T", b0);
            println!("{:<20} {:>5} {:>8} {:>8} {:>8} {:>6}", "tissue", "PD", "T1 ms", "T2 ms", "T2* ms", "ADC");
            for t in 0..TISSUE_NAMES.len() {
                if TISSUE_BASE[t][0] == 0.0 { continue; }
                let p = tissue_props(t, b0, 0.0, 0.0);
                println!("{:<20} {:>5.2} {:>8.0} {:>8.0} {:>8.0} {:>6.2}",
                    TISSUE_NAMES[t], p.pd, p.t1, p.t2, p.t2star, p.adc);
            }
        }
        _ => {
            println!("mri — MRI physics simulator (Bloch -> k-space -> image)");
            println!("usage: mri validate | presets | sim <preset> | tissues [B0]");
            println!("GUI: run mri-gui (serves the interactive UI on 127.0.0.1)");
        }
    }
}
