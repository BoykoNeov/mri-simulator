//! Procedural phantoms. Each voxel carries a tissue class plus the extra
//! maps a real scanner sees: B0 offset (ppm), flow velocity, gadolinium
//! uptake and fat fraction. Coordinates x,y in [-1,1], y down (image rows),
//! frontal/anterior at y = -1. Radiological convention (patient right on
//! image left) for brain/abdomen.

pub const T_AIR: u8 = 0;
pub const T_FAT: u8 = 1;
pub const T_WM: u8 = 2;
pub const T_GM: u8 = 3;
pub const T_CSF: u8 = 4;
pub const T_BLOOD: u8 = 5;
pub const T_LESION: u8 = 6;
pub const T_BONE: u8 = 7;
pub const T_MUSCLE: u8 = 8;
pub const T_INFARCT: u8 = 9;
pub const T_CARTILAGE: u8 = 10;
pub const N_TISSUES: usize = 11;

pub const TISSUE_NAMES: [&str; N_TISSUES] = [
    "Air", "Fat", "White matter", "Gray matter", "CSF / fluid", "Blood",
    "Lesion / edema", "Bone / meniscus", "Muscle / liver", "Acute infarct",
    "Cartilage / spleen",
];

/// Base tissue properties at 1.5 T: [PD, T1 ms, T2 ms, T2* ms, ADC 1e-3 mm2/s].
/// Representative literature values (Stanisz et al. 2005; Gold et al.;
/// standard relaxometry tables). Real values vary with age, region and
/// sequence; these are the anchors the contrast equations are checked with.
pub const TISSUE_BASE: [[f64; 5]; N_TISSUES] = [
    [0.00, 1.0, 1.0, 1.0, 0.0],       // air
    [0.90, 280.0, 80.0, 60.0, 0.10],  // fat
    [0.70, 850.0, 80.0, 65.0, 0.80],  // white matter
    [0.85, 1300.0, 100.0, 80.0, 0.85],// gray matter
    [1.00, 4000.0, 2000.0, 1500.0, 3.00], // CSF
    [0.95, 1600.0, 180.0, 120.0, 1.60],   // arterial blood
    [0.90, 1400.0, 160.0, 120.0, 1.40],   // tumor / vasogenic edema
    [0.10, 400.0, 0.5, 0.4, 0.10],    // cortical bone / meniscus
    [0.80, 950.0, 50.0, 40.0, 1.10],  // skeletal muscle (liver: shorter T1)
    [0.85, 1200.0, 110.0, 85.0, 0.45],// acute infarct, restricted diffusion
    [0.75, 1100.0, 45.0, 35.0, 1.20], // cartilage / spleen
];

#[derive(Clone, Copy, Default)]
pub struct Voxel {
    pub tissue: u8,
    pub pd_scale: f64,
    /// Local B0 offset, ppm (susceptibility + shim residual, before shim scale).
    pub df_ppm: f64,
    /// Through-plane flow velocity, cm/s (signed).
    pub flow_cm_s: f64,
    /// Gadolinium uptake 0..1 (blood-brain barrier breakdown, vessels, kidney).
    pub enhance: f64,
    /// Fat fraction of the voxel signal 0..1 (chemical-shift source).
    pub fat_frac: f64,
    /// Diffusion fractional anisotropy 0..1 (white-matter tracts).
    pub fa: f64,
    /// Dominant fibre direction, degrees in image plane (0 = left-right).
    pub fiber_angle_deg: f64,
}

fn ell(x: f64, y: f64, cx: f64, cy: f64, rx: f64, ry: f64) -> f64 {
    let dx = (x - cx) / rx;
    let dy = (y - cy) / ry;
    (dx * dx + dy * dy).sqrt()
}
fn circ(x: f64, y: f64, cx: f64, cy: f64, r: f64) -> f64 {
    ell(x, y, cx, cy, r, r)
}
fn texture(x: f64, y: f64) -> f64 {
    1.0 + 0.035 * (13.0 * x + 7.0 * y).sin() * (11.0 * y - 5.0 * x).cos()
        + 0.02 * (29.0 * x - 17.0 * y).sin()
}

fn vox(tissue: u8, x: f64, y: f64) -> Voxel {
    Voxel {
        tissue,
        pd_scale: texture(x, y),
        df_ppm: 0.0,
        flow_cm_s: 0.0,
        enhance: 0.02,
        fat_frac: if tissue == T_FAT { 1.0 } else { 0.0 },
        fa: match tissue {
            T_WM => 0.75,
            T_MUSCLE => 0.35,
            T_CARTILAGE => 0.25,
            _ => 0.05,
        },
        fiber_angle_deg: 0.0,
    }
}

/// Through-plane variant: anatomy shrinks toward the poles and
/// drifts slightly, as a real head/body cross-section does.
/// z in [-1, 1] across the slice stack; z = 0 is the reference slice.
pub fn phantom_at_z(kind: usize, x: f64, y: f64, z: f64) -> Voxel {
    if z == 0.0 {
        return phantom_at(kind, x, y);
    }
    let scale = 1.0 - 0.20 * z * z;
    phantom_at(kind, x / scale + 0.07 * z, y / scale + 0.05 * z)
}

pub fn phantom_at(kind: usize, x: f64, y: f64) -> Voxel {
    match kind {
        1 => knee(x, y),
        2 => resolution(x, y),
        3 => abdomen(x, y),
        _ => brain(x, y),
    }
}

fn brain(x: f64, y: f64) -> Voxel {
    // smooth shim residual + frontal-sinus / ear-canal susceptibility lobes
    let mut df = 0.18 * x + 0.12 * y + 0.25 * (x * x - y * y);
    df += 1.6 * (-((x).powi(2) + (y + 0.80).powi(2)) / 0.012).exp();
    df -= 0.9 * (-((x.abs() - 0.58).powi(2) + (y - 0.52).powi(2)) / 0.010).exp();

    let q = ell(x, y, 0.0, 0.0, 0.78, 0.93);
    if q > 1.0 {
        // eyes sit proud of the frontal scalp line in this stylised slice
        if circ(x, y, 0.30, -0.86, 0.085) < 1.0 || circ(x, y, -0.30, -0.86, 0.085) < 1.0 {
            let mut v = vox(T_CSF, x, y);
            v.df_ppm = df;
            return v;
        }
        let mut v = vox(T_AIR, x, y);
        v.pd_scale = 0.0;
        v.df_ppm = df;
        return v;
    }
    let mut v = if q > 0.965 {
        vox(T_FAT, x, y) // scalp
    } else if q > 0.925 {
        vox(T_BONE, x, y) // skull table
    } else {
        // cortex ribbon with gyral undulation, WM core
        let theta = y.atan2(x);
        let cortex_inner = 0.795 + 0.030 * (9.0 * theta + 1.7).sin()
            + 0.018 * (17.0 * theta).sin();
        if q > cortex_inner {
            vox(T_GM, x, y)
        } else {
            vox(T_WM, x, y)
        }
    };
    if q <= 0.925 {
        // deep gray nuclei
        if ell(x, y, 0.31, 0.04, 0.13, 0.17) < 1.0 || ell(x, y, -0.31, 0.04, 0.13, 0.17) < 1.0
            || ell(x, y, 0.15, 0.16, 0.10, 0.12) < 1.0 || ell(x, y, -0.15, 0.16, 0.10, 0.12) < 1.0
        {
            v = vox(T_GM, x, y);
        }
        // ventricles: frontal/occipital horns + third ventricle slit
        if ell(x, y, 0.17, -0.10, 0.085, 0.24) < 1.0 || ell(x, y, -0.17, -0.10, 0.085, 0.24) < 1.0
            || ell(x, y, 0.20, 0.34, 0.07, 0.13) < 1.0 || ell(x, y, -0.20, 0.34, 0.07, 0.13) < 1.0
            || (x.abs() < 0.018 && (-0.05..0.30).contains(&y))
        {
            v = vox(T_CSF, x, y);
            v.flow_cm_s = 1.5;
        }
        // sulcal CSF flecks in the cortex ribbon
        let theta = y.atan2(x);
        if q > 0.86 && (23.0 * theta + 4.0 * q).sin() > 0.93 {
            v = vox(T_CSF, x, y);
        }
        // tumor with vasogenic edema halo and enhancing rim (image right)
        let d_tumor = circ(x, y, 0.40, 0.30, 1.0);
        if d_tumor < 0.24 {
            v = vox(T_LESION, x, y);
            v.enhance = if d_tumor < 0.115 {
                0.25 // necrotic-ish core
            } else if d_tumor < 0.165 {
                1.0 // enhancing rim: broken blood-brain barrier
            } else {
                0.08 // edema
            };
            v.pd_scale *= if d_tumor < 0.165 { 1.0 } else { 0.92 };
        }
        // acute infarct: restricted diffusion, faint early enhancement
        if circ(x, y, -0.47, -0.32, 0.095) < 1.0 {
            v = vox(T_INFARCT, x, y);
            v.enhance = 0.10;
        }
        // vessels: carotids, MCAs, basilar, sagittal + transverse sinuses
        let vessels = [
            (0.18, -0.56, 0.038, 80.0), (-0.18, -0.56, 0.038, 80.0),
            (0.53, -0.06, 0.034, 60.0), (-0.53, -0.06, 0.034, 60.0),
            (0.0, 0.47, 0.036, 55.0), (0.0, -0.875, 0.040, -25.0),
            (0.55, 0.62, 0.040, -30.0), (-0.55, 0.62, 0.040, -30.0),
        ];
        for (cx, cy, r, vel) in vessels {
            if circ(x, y, cx, cy, r) < 1.0 {
                v = vox(T_BLOOD, x, y);
                v.flow_cm_s = vel;
                v.enhance = 0.65;
            }
        }
        // frontal sinus air
        if ell(x, y, 0.0, -0.815, 0.13, 0.055) < 1.0 {
            v = vox(T_AIR, x, y);
            v.pd_scale = 0.0;
        }
    }
    if v.tissue == T_WM {
        // stylised tract orientation, mirror-symmetric and continuous:
        // corpus callosum left-right at the midline, fanning into the
        // forceps front and back, turning to front-back in the internal
        // capsule / corona radiata laterally
        let ramp = |v: f64, a: f64, b: f64| {
            let t = ((v - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let lateral = ramp(x.abs(), 0.20, 0.36) * (1.0 - ramp(y.abs(), 0.35, 0.70));
        let forceps = 40.0 * ramp(y.abs(), 0.20, 0.55) * ramp(x.abs(), 0.0, 0.20);
        let mag = forceps * (1.0 - lateral) + 90.0 * lateral;
        v.fiber_angle_deg = if x * y < 0.0 { -mag } else { mag };
    }
    v.df_ppm = df;
    v
}

fn knee(x: f64, y: f64) -> Voxel {
    // Sagittal knee: femur top, tibia bottom, patella front (left, x<0).
    let mut df = 0.15 * x - 0.10 * y;
    df -= 0.8 * (-((x + 0.75).powi(2) + (y - 0.1).powi(2)) / 0.02).exp();
    let q = ell(x, y, 0.02, 0.0, 0.86, 0.95);
    if q > 1.0 {
        let mut v = vox(T_AIR, x, y);
        v.pd_scale = 0.0;
        v.df_ppm = df;
        return v;
    }
    let mut v = if q > 0.94 {
        vox(T_FAT, x, y) // subcutaneous fat
    } else if x > 0.42 {
        vox(T_MUSCLE, x, y) // posterior calf / hamstring muscle
    } else {
        vox(T_FAT, x, y) // fat pad / marrow default
    };
    // femur: cortical shell + fatty marrow, rounded condyle
    let femur = ell(x, y, 0.05, -0.52, 0.52, 0.46);
    if femur < 1.0 {
        v = if femur > 0.90 { vox(T_BONE, x, y) } else { vox(T_FAT, x, y) };
        v.fat_frac = if femur > 0.90 { 0.0 } else { 0.85 };
    }
    // tibia plateau
    if y > 0.30 && x > -0.55 && x < 0.55 {
        let shell = y > 0.86 || x < -0.48 || x > 0.48;
        v = if shell { vox(T_BONE, x, y) } else { vox(T_FAT, x, y) };
        if !shell {
            v.fat_frac = 0.85;
        }
    }
    // articular cartilage: thin bright-ish layers facing the joint space
    if ell(x, y, 0.05, -0.52, 0.55, 0.49) < 1.0 && femur >= 1.0 && y < 0.05 {
        v = vox(T_CARTILAGE, x, y);
    }
    if (0.24..0.30).contains(&y) && (-0.45..0.45).contains(&x) {
        v = vox(T_CARTILAGE, x, y);
    }
    // joint fluid
    if ell(x, y, -0.05, 0.10, 0.42, 0.13) < 1.0 {
        v = vox(T_CSF, x, y);
    }
    // meniscus: dark wedge posteriorly
    if ell(x, y, 0.34, 0.16, 0.16, 0.09) < 1.0 {
        v = vox(T_BONE, x, y);
    }
    // ACL: dark diagonal band
    let acl_d = ((x + 0.05) * 0.83 - (y - 0.05) * 0.55).abs();
    if acl_d < 0.035 && (-0.25..0.30).contains(&x) && (-0.15..0.28).contains(&y) {
        v = vox(T_BONE, x, y);
    }
    // patella + quadriceps tendon
    if ell(x, y, -0.62, -0.28, 0.13, 0.24) < 1.0 {
        let q2 = ell(x, y, -0.62, -0.28, 0.13, 0.24);
        v = if q2 > 0.82 { vox(T_BONE, x, y) } else { vox(T_FAT, x, y) };
    }
    if (-0.72..-0.58).contains(&x) && (-0.85..-0.45).contains(&y) {
        v = vox(T_BONE, x, y); // tendon, near-zero T2
    }
    // popliteal vessels
    if circ(x, y, 0.62, 0.05, 0.045) < 1.0 {
        v = vox(T_BLOOD, x, y);
        v.flow_cm_s = 45.0;
        v.enhance = 0.65;
    }
    // bone-marrow edema lesion in femur (fat-sat / STIR teaching)
    if circ(x, y, -0.12, -0.42, 0.14) < 1.0 {
        v = vox(T_LESION, x, y);
        v.fat_frac = 0.25;
        v.enhance = 0.5;
    }
    v.df_ppm = df;
    v
}

fn resolution(x: f64, y: f64) -> Voxel {
    // ACR-style QA phantom: uniform disk, bar groups of decreasing pitch,
    // point-source grid, fat ring. Built to make Gibbs / aliasing / PSF
    // effects visible rather than anatomical.
    let df = 0.10 * x + 0.08 * y;
    let q = circ(x, y, 0.0, 0.0, 0.92);
    if q > 1.0 {
        let mut v = vox(T_AIR, x, y);
        v.pd_scale = 0.0;
        v.df_ppm = df;
        return v;
    }
    let mut v = if q > 0.94 { vox(T_FAT, x, y) } else { vox(T_GM, x, y) };
    v.pd_scale = 1.0; // uniform: no texture, ringing must be honest
    // bar groups: four quadrants, pitch halving toward centre
    let groups = [
        (-0.45, -0.45, 0.16), (0.45, -0.45, 0.08),
        (-0.45, 0.45, 0.04), (0.45, 0.45, 0.02),
    ];
    for (cx, cy, pitch) in groups {
        if (x - cx).abs() < 0.30 && (y - cy).abs() < 0.30 {
            let phase = ((x - cx) / pitch).floor() as i64;
            v = vox(if phase % 2 == 0 { T_WM } else { T_CSF }, x, y);
            v.pd_scale = 1.0;
        }
    }
    // point sources along the centre cross
    for i in -3..=3 {
        let p = i as f64 * 0.22;
        if circ(x, y, p, 0.0, 0.018) < 1.0 || circ(x, y, 0.0, p, 0.018) < 1.0 {
            v = vox(T_BLOOD, x, y);
            v.pd_scale = 1.6;
            v.flow_cm_s = 0.0;
        }
    }
    // low-contrast disks (CNR teaching)
    if circ(x, y, -0.62, 0.0, 0.10) < 1.0 {
        v = vox(T_WM, x, y);
        v.pd_scale = 1.0;
    }
    if circ(x, y, 0.62, 0.0, 0.10) < 1.0 {
        v = vox(T_LESION, x, y);
        v.pd_scale = 1.0;
    }
    v.df_ppm = df;
    v
}

fn abdomen(x: f64, y: f64) -> Voxel {
    let mut df = 0.22 * x + 0.10 * y;
    df += 1.1 * (-((x - 0.25).powi(2) + (y + 0.55).powi(2)) / 0.015).exp();
    let q = ell(x, y, 0.0, 0.0, 0.94, 0.80);
    if q > 1.0 {
        let mut v = vox(T_AIR, x, y);
        v.pd_scale = 0.0;
        v.df_ppm = df;
        return v;
    }
    let mut v = if q > 0.90 {
        vox(T_FAT, x, y) // subcutaneous fat
    } else if q > 0.845 {
        vox(T_MUSCLE, x, y) // abdominal wall
    } else {
        vox(T_FAT, x, y) // visceral fat background
    };
    if q <= 0.845 {
        // liver (image left = patient right), spleen (image right)
        if ell(x, y, -0.38, -0.18, 0.42, 0.34) < 1.0 {
            v = vox(T_MUSCLE, x, y);
            v.enhance = 0.35;
        }
        if ell(x, y, 0.58, -0.05, 0.20, 0.30) < 1.0 {
            v = vox(T_CARTILAGE, x, y); // spleen relaxometry stand-in
            v.enhance = 0.55;
        }
        // liver lesion, rim-enhancing
        let d = circ(x, y, -0.48, -0.28, 1.0);
        if d < 0.15 {
            v = vox(T_LESION, x, y);
            v.enhance = if d > 0.10 { 0.95 } else { 0.35 };
        }
        // gallbladder fluid
        if ell(x, y, -0.18, -0.42, 0.07, 0.11) < 1.0 {
            v = vox(T_CSF, x, y);
        }
        // kidneys: cortex enhances strongly, medulla less
        for cx in [-0.42, 0.42] {
            let k = ell(x, y, cx, 0.34, 0.16, 0.22);
            if k < 1.0 {
                v = if k > 0.72 { vox(T_GM, x, y) } else { vox(T_WM, x, y) };
                v.enhance = if k > 0.72 { 0.95 } else { 0.55 };
            }
        }
        // aorta + IVC
        if circ(x, y, -0.09, 0.16, 0.055) < 1.0 {
            v = vox(T_BLOOD, x, y);
            v.flow_cm_s = 70.0;
            v.enhance = 0.7;
        }
        if circ(x, y, 0.11, 0.16, 0.065) < 1.0 {
            v = vox(T_BLOOD, x, y);
            v.flow_cm_s = -18.0;
            v.enhance = 0.45;
        }
        // vertebral body: cortical shell, fatty marrow, canal CSF behind
        let vert = ell(x, y, 0.0, 0.42, 0.17, 0.15);
        if vert < 1.0 {
            v = if vert > 0.85 { vox(T_BONE, x, y) } else { vox(T_FAT, x, y) };
            if vert <= 0.85 {
                v.fat_frac = 0.8;
            }
        }
        if circ(x, y, 0.0, 0.62, 0.07) < 1.0 {
            v = vox(T_CSF, x, y);
        }
        // bowel gas loops anteriorly
        for (cx, cy) in [(0.25, -0.55), (0.05, -0.62), (-0.05, -0.50)] {
            if ell(x, y, cx, cy, 0.11, 0.07) < 1.0 {
                v = vox(T_AIR, x, y);
                v.pd_scale = 0.0;
            }
        }
        // paraspinal muscle
        if ell(x, y, 0.30, 0.55, 0.20, 0.16) < 1.0 || ell(x, y, -0.30, 0.55, 0.20, 0.16) < 1.0 {
            v = vox(T_MUSCLE, x, y);
        }
    }
    v.df_ppm = df;
    v
}
