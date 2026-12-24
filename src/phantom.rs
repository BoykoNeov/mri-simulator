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
    /// Length of the unit fibre direction projected on the image plane
    /// (1 = in plane, 0 = straight through it).
    pub fiber_in_plane: f64,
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
        fiber_in_plane: 1.0,
    }
}

pub const AXIAL: usize = 0;
pub const SAGITTAL: usize = 1;
pub const CORONAL: usize = 2;
/// Millimetres per phantom unit: the phantoms are described in units of half
/// the 240 mm reference field of view.
pub const MM_PER_UNIT: f64 = 120.0;

/// Brain and knee are solids that can be cut in any plane; the resolution
/// grid and the abdomen are single pictures.
pub fn is_solid(kind: usize) -> bool {
    kind < 2
}

/// Body coordinates of image point (u, v) on a slice at offset `w`, all in
/// phantom units. Body axes: x toward the patient's left, y toward the back,
/// z toward the top. Images follow the radiological convention: axial seen
/// from the feet, coronal from the front, sagittal with the face to the left.
pub fn slice_to_body(plane: usize, u: f64, v: f64, w: f64) -> [f64; 3] {
    match plane {
        SAGITTAL => [w, u, -v],
        CORONAL => [u, w, -v],
        _ => [u, v, w],
    }
}

/// Voxel of a solid phantom as seen by a slice: `flow_cm_s` is the velocity through the
/// slice and the fibre direction is projected on it.
pub fn solid_on_slice(kind: usize, plane: usize, u: f64, v: f64, w: f64) -> Voxel {
    let [x, y, z] = slice_to_body(plane, u, v, w);
    let (mut vox, flow, tilt) = if kind == 1 { knee3(x, y, z) } else { brain3(x, y, z) };
    vox.flow_cm_s = flow[match plane { SAGITTAL => 0, CORONAL => 1, _ => 2 }];
    if vox.tissue == T_WM && (plane != AXIAL || tilt != 0.0) {
        let a = vox.fiber_angle_deg.to_radians();
        let (up, flat) = tilt.sin_cos();
        let (dx, dy, dz) = (flat * a.cos(), flat * a.sin(), up);
        let (du, dv) = match plane {
            SAGITTAL => (dy, -dz),
            CORONAL => (dx, -dz),
            _ => (dx, dy),
        };
        vox.fiber_in_plane = du.hypot(dv).min(1.0);
        if vox.fiber_in_plane > 1e-9 {
            // directions are axes: fold to -90..90
            let deg = dv.atan2(du).to_degrees();
            vox.fiber_angle_deg = if deg > 90.0 { deg - 180.0 } else if deg < -90.0 { deg + 180.0 } else { deg };
        }
    }
    vox
}

/// Through-plane variant for the 2D phantoms (grid, abdomen): the
/// picture shrinks toward the ends of the stack and drifts slightly.
/// z in [-1, 1] across the slice stack; z = 0 is the reference slice.
/// Brain and knee are real 3D objects instead, see `brain3` and `knee3`.
pub fn phantom_at_z(kind: usize, x: f64, y: f64, z: f64) -> Voxel {
    if z == 0.0 {
        return phantom_at(kind, x, y);
    }
    let scale = 1.0 - 0.20 * z * z;
    phantom_at(kind, x / scale + 0.07 * z, y / scale + 0.05 * z)
}

pub fn phantom_at(kind: usize, x: f64, y: f64) -> Voxel {
    match kind {
        1 => solid_on_slice(1, SAGITTAL, x, y, 0.0),
        2 => resolution(x, y),
        3 => abdomen(x, y),
        _ => solid_on_slice(0, AXIAL, x, y, 0.0),
    }
}

fn ell3(p: [f64; 3], c: [f64; 3], r: [f64; 3]) -> f64 {
    (0..3).map(|i| ((p[i] - c[i]) / r[i]).powi(2)).sum::<f64>().sqrt()
}

/// Smooth step from 0 at `a` to 1 at `b`.
fn ramp(v: f64, a: f64, b: f64) -> f64 {
    let t = ((v - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The head in three dimensions. Returns the voxel, its flow velocity (cm/s,
/// head axes) and the fibre tilt out of the axial plane (rad).
///
/// Stylised, not an atlas: z = 0 is the reference axial slice, a composite
/// that shows eyes, deep nuclei, ventricles, tumor and infarct together. Every
/// structure is a solid whose cut at z = 0 is that slice. Below it come the
/// skull base, cerebellum, brainstem, face and neck.
fn brain3(x: f64, y: f64, z: f64) -> (Voxel, [f64; 3], f64) {
    let p = [x, y, z];
    let vox = |tissue: u8| vox(tissue, x + 0.6 * z, y - 0.4 * z);
    // smooth shim residual + frontal-sinus / ear-canal susceptibility lobes,
    // and one above the nasal cavity
    let mut df = 0.18 * x + 0.12 * y + 0.25 * (x * x - y * y) + 0.15 * z;
    df += 1.6 * (-(x.powi(2) + (y + 0.80).powi(2) + z * z) / 0.012).exp();
    df -= 0.9 * (-((x.abs() - 0.58).powi(2) + (y - 0.52).powi(2) + z * z) / 0.010).exp();
    if z < 0.0 {
        df += 1.2 * ramp(-z, 0.0, 0.2) * (-(x * x + (y + 0.55).powi(2) + (z + 0.34).powi(2)) / 0.03).exp();
    }
    let still = [0.0; 3];
    let with_df = |mut v: Voxel| {
        v.df_ppm = df;
        if v.tissue == T_AIR {
            v.pd_scale = 0.0;
        }
        v
    };

    // vessels are tubes: (centre at this z, radius, velocity along z, z range)
    let s = ramp(-z, 0.10, 0.50); // carotids run back as they descend
    let tubes = [
        (0.18 + 0.07 * s, -0.56 + 0.62 * s, 0.038, 80.0, -1.0, 0.05),
        (-0.18 - 0.07 * s, -0.56 + 0.62 * s, 0.038, 80.0, -1.0, 0.05),
        (0.53, -0.06, 0.034, 60.0, -0.10, 0.10),
        (-0.53, -0.06, 0.034, 60.0, -0.10, 0.10),
        (0.0, 0.47, 0.036, 55.0, -0.10, 0.12),
        (0.55, 0.62, 0.040, -30.0, -0.10, 0.06),
        (-0.55, 0.62, 0.040, -30.0, -0.10, 0.06),
    ];
    let mut vessel = tubes.iter()
        .find(|t| (t.4..=t.5).contains(&z) && circ(x, y, t.0, t.1, t.2) < 1.0)
        .map(|t| [0.0, 0.0, t.3]);

    // cranial cavity: distance measure q = 1 on the scalp
    let rz = if z > 0.0 { 0.80 } else { 0.78 };
    let q2 = ell(x, y, 0.0, 0.0, 0.78, 0.93);
    let q = if z == 0.0 { q2 } else { q2.hypot(z / rz) };
    // superior sagittal sinus: under the skull along the midline, from the
    // front over the vertex to the back
    let qm = (y / 0.93).hypot(z / rz);
    if z > -0.05 && (y < 0.0 || z > 0.12) && circ(x, qm * 0.93, 0.0, 0.875, 0.040) < 1.0 {
        let (ty, tz) = (-z / (rz * rz), y / (0.93 * 0.93)); // tangent of the arch
        let l = ty.hypot(tz).max(1e-9);
        vessel = Some([0.0, 25.0 * ty / l, 25.0 * tz / l]);
    }

    // floors: the cerebrum rests on the anterior and middle skull base and,
    // at the back, on the tentorium; the posterior fossa lies below that
    let cerebral_floor = -0.28 - 0.12 * ramp(y, -0.42, -0.28) + 0.20 * ramp(y, -0.02, 0.14);
    const FOSSA_FLOOR: f64 = -0.64;
    let in_skull = q <= 0.925;
    let cerebrum = z > cerebral_floor;
    let fossa = !cerebrum && y > 0.0 && z > FOSSA_FLOOR && q <= 1.0;

    // soft tissue outside the cranium
    let face = ell3(p, [0.0, -0.42, -0.42], [0.55, 0.52, 0.50]);
    let neck = if z < -0.35 { ell(x, y, 0.0, 0.22, 0.42, 0.42) } else { 9.0 };

    if q > 1.0 || !(cerebrum || fossa) {
        // eyes sit proud of the frontal scalp line in this stylised head
        let eye = |cx: f64| ell3(p, [cx, -0.86, 0.0], [0.085; 3]) < 1.0;
        if q > 1.0 && (eye(0.30) || eye(-0.30)) {
            return (with_df(vox(T_CSF)), still, 0.0);
        }
        let skin = q.min(face).min(neck);
        if skin > 1.0 {
            return (with_df(vox(T_AIR)), still, 0.0);
        }
        // spinal canal, vertebrae, airways, jaw, skull base; muscle elsewhere
        let spine = circ(x, y, 0.0, 0.20, 1.0);
        let base_plate = in_skull && (z > cerebral_floor - 0.035 && y <= 0.0 || z > FOSSA_FLOOR - 0.035 && y > -0.035); // floor and front wall
        let nasal = ell3(p, [0.0, -0.58, -0.45], [0.10, 0.24, 0.11]) < 1.0 && x.abs() > 0.012;
        let airway = z < -0.45 && ell(x, y, 0.0, -0.12, 0.08, 0.05) < 1.0;
        let jaw = (-0.80..-0.68).contains(&z) && y < -0.30 && (0.72..0.86).contains(&face);
        let mut v = if skin > 0.93 {
            vox(T_FAT)
        } else if spine < 0.050 {
            vox(T_WM)
        } else if spine < 0.080 {
            vox(T_CSF)
        } else if nasal || airway {
            vox(T_AIR)
        } else if base_plate || jaw || (z < FOSSA_FLOOR && spine < 0.12) {
            vox(T_BONE)
        } else {
            vox(T_MUSCLE)
        };
        let mut flow = still;
        if let (Some(f), true) = (vessel, skin < 0.93) {
            v = vox(T_BLOOD);
            v.enhance = 0.65;
            flow = f;
        }
        return (with_df(v), flow, if v.tissue == T_WM { 1.5 } else { 0.0 });
    }

    if !in_skull {
        let scalp = if face.min(neck) < 0.93 { T_MUSCLE } else { T_FAT };
        return (with_df(vox(if q > 0.965 { scalp } else { T_BONE })), still, 0.0);
    }

    let mut flow = still;
    let mut tilt = 0.0;
    let mut v;
    let theta = y.atan2(x);
    if fossa {
        // cerebellum with folia, brainstem running into the cord, fluid around
        let cerebellum = ell3(p, [0.0, 0.44, -0.42], [0.58, 0.44, 0.225]);
        let stem = ell(x, y, 0.0, 0.10 + 0.10 * ramp(-z, 0.45, 0.64), 0.10 - 0.05 * ramp(-z, 0.45, 0.64), 0.09 - 0.04 * ramp(-z, 0.45, 0.64));
        v = if ell3(p, [0.0, 0.24, -0.42], [0.07, 0.05, 0.08]) < 1.0 {
            vox(T_CSF) // fourth ventricle
        } else if stem < 1.0 {
            tilt = 1.5;
            vox(T_WM)
        } else if cerebellum < 1.0 {
            let folia = (38.0 * z + 9.0 * (y - 0.42).hypot(x)).sin();
            vox(if cerebellum > 0.62 + 0.22 * folia { T_GM } else { T_WM })
        } else {
            vox(T_CSF)
        };
    } else {
        // cortex ribbon with gyral undulation, WM core; cortex also lines the
        // underside of the hemispheres
        let cortex_inner = 0.795 + 0.030 * (9.0 * theta + 1.7 + 8.0 * z).sin()
            + 0.018 * (17.0 * theta - 14.0 * z).sin();
        let underside = z - cerebral_floor < 0.07 && x.abs() > 0.10;
        v = vox(if q > cortex_inner || underside { T_GM } else { T_WM });
        // midbrain joins the brainstem below to the hemispheres
        if z < -0.05 && ell(x, y, 0.0, 0.10, 0.10, 0.09) < 1.0 {
            v = vox(T_WM);
            tilt = 1.5 * ramp(-z, 0.05, 0.15);
        }
        // deep gray nuclei
        let ax = x.abs();
        if ell3([ax, y, z], [0.31, 0.04, 0.0], [0.13, 0.17, 0.16]) < 1.0
            || ell3([ax, y, z], [0.15, 0.16, 0.0], [0.10, 0.12, 0.13]) < 1.0
        {
            v = vox(T_GM);
        }
        // ventricles: frontal/occipital horns + third ventricle slit
        if ell3([ax, y, z], [0.17, -0.10, 0.0], [0.085, 0.24, 0.16]) < 1.0
            || ell3([ax, y, z], [0.20, 0.34, 0.0], [0.07, 0.13, 0.10]) < 1.0
            || (ax < 0.018 && (-0.05..0.30).contains(&y) && ((y - 0.125) / 0.176).hypot(z / 0.13) < 1.0)
        {
            v = vox(T_CSF);
            flow = [0.0, 0.0, 1.5];
        }
        // sulcal CSF flecks in the cortex ribbon
        if q > 0.86 && (23.0 * theta + 4.0 * q + 9.0 * z).sin() > 0.93 {
            v = vox(T_CSF);
            flow = still;
        }
        // tumor with vasogenic edema halo and enhancing rim (image right)
        let d_tumor = ell3(p, TUMOR, [1.0; 3]);
        if d_tumor < 0.24 {
            v = vox(T_LESION);
            v.enhance = if d_tumor < 0.115 {
                0.25 // necrotic-ish core
            } else if d_tumor < 0.165 {
                1.0 // enhancing rim: broken blood-brain barrier
            } else {
                0.08 // edema
            };
            v.pd_scale *= if d_tumor < 0.165 { 1.0 } else { 0.92 };
            flow = still;
        }
        // acute infarct: restricted diffusion, faint early enhancement
        if ell3(p, [-0.47, -0.32, 0.0], INFARCT_RADII) < 1.0 {
            v = vox(T_INFARCT);
            v.enhance = 0.10;
            flow = still;
        }
        // small enhancing nodule well above the reference slice: thin slices
        // show it, thick ones average it away
        if ell3(p, NODULE, [NODULE_RADIUS; 3]) < 1.0 {
            v = vox(T_LESION);
            v.enhance = 1.0;
        }
        // frontal sinus air
        if ell3(p, [0.0, -0.815, 0.0], [0.13, 0.055, 0.10]) < 1.0 {
            return (with_df(vox(T_AIR)), still, 0.0);
        }
    }
    if let Some(f) = vessel {
        v = vox(T_BLOOD);
        v.enhance = 0.65;
        flow = f;
    }
    if v.tissue == T_WM && !fossa {
        // stylised tract orientation, mirror-symmetric and continuous:
        // corpus callosum left-right at the midline, fanning into the
        // forceps front and back, turning to front-back in the internal
        // capsule / corona radiata laterally, which tilts toward the vertex
        // away from the reference slice
        let lateral = ramp(x.abs(), 0.20, 0.36) * (1.0 - ramp(y.abs(), 0.35, 0.70));
        let forceps = 40.0 * ramp(y.abs(), 0.20, 0.55) * ramp(x.abs(), 0.0, 0.20);
        let mag = forceps * (1.0 - lateral) + 90.0 * lateral;
        v.fiber_angle_deg = if x * y < 0.0 { -mag } else { mag };
        tilt = f64::max(tilt, 1.2 * lateral * ramp(z.abs(), 0.0, 0.25));
    }
    (with_df(v), flow, tilt)
}

/// Tumor centre, infarct radii and the small nodule, in phantom units.
pub const TUMOR: [f64; 3] = [0.40, 0.30, 0.0];
pub const INFARCT_RADII: [f64; 3] = [0.095, 0.095, 0.14];
pub const NODULE: [f64; 3] = [-0.25, 0.25, 0.30];
pub const NODULE_RADIUS: f64 = 0.025;

/// Distance from `p` to the segment `a`-`b`.
fn segment(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let d: [f64; 3] = std::array::from_fn(|i| b[i] - a[i]);
    let along: f64 = (0..3).map(|i| (p[i] - a[i]) * d[i]).sum::<f64>() / d.iter().map(|v| v * v).sum::<f64>();
    let t = along.clamp(0.0, 1.0);
    (0..3).map(|i| (p[i] - a[i] - t * d[i]).powi(2)).sum::<f64>().sqrt()
}

/// Marrow-edema lesion of the knee: a sphere in the medial condyle.
pub const KNEE_EDEMA: [f64; 3] = [0.0, -0.12, 0.42];
pub const KNEE_EDEMA_RADIUS: f64 = 0.14;

/// A left knee in three dimensions, in the same body axes as the head: x to
/// the patient's left (lateral), y to the back, z up. Returns voxel, flow
/// velocity (cm/s) and fibre tilt (always 0).
///
/// Stylised, and drawn about 1.7 times life size to fill the 240 mm field.
/// x = 0 is the reference sagittal slice, at the inner wall of the medial
/// condyle, where the PCL attaches; the joint's midline lies lateral to it.
fn knee3(x: f64, y: f64, z: f64) -> (Voxel, [f64; 3], f64) {
    const MID: f64 = 0.13; // joint midline
    const MEDIAL: f64 = -0.21; // centres of the two compartments
    const LATERAL: f64 = 0.47;
    // picture coordinates of the reference slice
    let (u, v) = (y, -z);
    let vox = |tissue: u8| vox(tissue, u + 0.6 * x, v + 0.4 * x);
    let dx = (x - MID).abs();
    // sideways closing of a solid: 0 within `core` of the midline, 1 where it
    // ends. Every core reaches past x = 0, so the reference slice is exact.
    let side = |core: f64, width: f64| ((dx - core).max(0.0) / width).powf(1.5);
    let solid = |cx: f64, cy: f64, rx: f64, ry: f64, s: f64| ell(u, v, cx, cy, rx, ry).hypot(s);

    let mut df = 0.15 * u - 0.10 * v + 0.05 * x;
    df -= 0.8 * (-((u + 0.75).powi(2) + (v - 0.1).powi(2) + x * x) / 0.02).exp();
    let still = [0.0; 3];
    let q = solid(0.02, 0.0, 0.86, 0.95, side(0.14, 0.60));
    if q > 1.0 {
        let mut air = vox(T_AIR);
        air.pd_scale = 0.0;
        air.df_ppm = df;
        return (air, still, 0.0);
    }
    let marrow = || {
        let mut m = vox(T_FAT);
        m.fat_frac = 0.85;
        m
    };
    // muscle at the back, and the vasti and shin muscles beside the bones
    let beside = dx > 0.24 && u > -0.42 && (v < -0.45 || v > 0.50);
    let mut out = vox(if q <= 0.94 && (u > 0.42 || beside) { T_MUSCLE } else { T_FAT });

    // femur: cortical shell + fatty marrow; two condyles, narrowing to a shaft
    let femur_side = side(0.20, 0.39 - 0.27 * ramp(z, 0.40, 0.80));
    let femur = solid(0.05, -0.52, 0.52, 0.46, femur_side);
    let notch = x > 0.03 && x < 0.23 && u > -0.18 && v > -0.42 + 0.9 * (x - MID).abs();
    if femur < 1.0 {
        out = if femur > 0.90 { vox(T_BONE) } else { marrow() };
    }
    // tibia: a wide plateau tapering to the shaft, with the spine between the
    // compartments; the fibula beside it
    let tibia_side = side(0.20, 0.36 - 0.24 * ramp(v, 0.38, 0.70));
    if v > 0.30 && tibia_side < 1.0 {
        let depth = 0.55 * (1.0 - tibia_side * tibia_side).sqrt();
        if u.abs() < depth {
            let shell = v > 0.86 || u.abs() > depth - 0.07 || tibia_side > 0.85;
            out = if shell { vox(T_BONE) } else { marrow() };
        }
    }
    let fibula = circ(x, u, 0.56, 0.36, 0.095);
    if v > 0.42 && q < 0.90 && fibula < 1.0 {
        out = if fibula > 0.72 || v < 0.45 { vox(T_BONE) } else { marrow() };
    }
    // articular cartilage: thin bright-ish layers facing the joint space
    if solid(0.05, -0.52, 0.55, 0.49, 0.95 * femur_side) < 1.0 && femur >= 1.0 && v < 0.05 {
        out = vox(T_CARTILAGE);
    }
    if (0.24..0.30).contains(&v) && u.abs() < 0.45 * (1.0 - tibia_side.min(1.0).powi(2)).sqrt() {
        out = vox(T_CARTILAGE);
    }
    // the notch between the condyles holds fat and the cruciate ligaments
    if notch && v < 0.0 && (femur < 1.0 || out.tissue == T_CARTILAGE) {
        out = vox(T_FAT);
    }
    // joint fluid
    if solid(-0.05, 0.10, 0.42, 0.13, side(0.20, 0.40)) < 1.0 {
        out = vox(T_CSF);
    }
    // menisci: a dark C on each plateau, open toward the midline. The
    // posterior horn is the wedge seen on the reference slice.
    for centre in [MEDIAL, LATERAL] {
        let outward = (x - centre) * (centre - MID).signum();
        let bend = 0.33 * (outward.max(0.0) / 0.27).powi(3);
        if (-0.21..0.27).contains(&outward)
            && (ell(u, v, 0.34 - bend, 0.16, 0.16, 0.09) < 1.0 
                // the front horn stops just short of the reference slice
                || outward > -0.19 && ell(u, v, -0.32 + bend, 0.17, 0.10, 0.07) < 1.0)
        {
            out = vox(T_BONE);
        }
    }
    // tibial spine between the compartments
    if x > 0.04 && ell(x, u, MID, 0.02, 0.09, 0.16) < 1.0 && v > 0.19 && v <= 0.30 {
        out = if v < 0.21 { vox(T_BONE) } else { marrow() };
    }
    // PCL: from the medial condyle at the front of the notch down and back
    let pcl = ((u + 0.05) * 0.83 - (v - 0.05) * 0.55).abs();
    if pcl < 0.035 && (-0.25..0.30).contains(&u) && (-0.15..0.28).contains(&v) && (-0.03..0.07).contains(&x) {
        out = vox(T_BONE);
    }
    // ACL: from the lateral condyle at the back down and forward
    if segment([x, y, z], [0.22, 0.20, 0.24], [0.13, -0.20, -0.27]) < 0.038 {
        out = vox(T_BONE);
    }
    // collateral ligaments: medial to the tibia, lateral to the fibula
    if segment([x, y, z], [-0.475, 0.0, 0.25], [-0.44, -0.05, -0.50]) < 0.020
        || segment([x, y, z], [0.735, 0.08, 0.25], [0.64, 0.34, -0.45]) < 0.020
    {
        out = vox(T_BONE);
    }
    // patella + quadriceps tendon
    let patella = solid(-0.62, -0.28, 0.13, 0.24, side(0.14, 0.22));
    if patella < 1.0 {
        // spongy bone drawn as pure fat, as on the reference slice
        out = vox(if patella > 0.82 { T_BONE } else { T_FAT });
    }
    if (-0.72..-0.58).contains(&u) && (-0.85..-0.45).contains(&v) && dx < 0.20 {
        out = vox(T_BONE); // tendon, near-zero T2
    }
    // popliteal artery running down the back, and a side branch toward the
    // medial side that crosses the reference slice
    let trunk = circ(x, u, 0.16, 0.62, 0.050) < 1.0 && q < 0.92;
    let branch = (-0.32..0.16).contains(&x) && circ(u, v, 0.62, 0.05, 0.045) < 1.0;
    let mut flow = still;
    if trunk || branch {
        out = vox(T_BLOOD);
        out.enhance = 0.65;
        flow = if trunk { [0.0, 0.0, -45.0] } else { [45.0, 0.0, 0.0] };
    }
    // bone-marrow edema lesion in femur (fat-sat / STIR teaching)
    if ell3([x, y, z], KNEE_EDEMA, [KNEE_EDEMA_RADIUS; 3]) < 1.0 {
        out = vox(T_LESION);
        out.fat_frac = 0.25;
        out.enhance = 0.5;
    }
    out.df_ppm = df;
    (out, flow, 0.0)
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
