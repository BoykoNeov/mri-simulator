# MRI Simulator v0.6.0

Interactive MRI physics: Bloch equations -> k-space -> T1/T2 contrast,
artifacts, flow, diffusion. One zero-crate Rust core runs on Windows
desktop and in the browser (WASM) with identical physics, so the two
can never drift apart. Validated against 82/82 physics anchors
(`mri validate`); simplifications are documented in `docs/MODEL.md`.

**Live demo:** https://boykoneov.github.io/mri-simulator/
**Source:** https://github.com/BoykoNeov/mri-simulator

Educational simulator — not for diagnosis.

## Run it

- **Browser**: open the live demo above, or the single-file
  `index.html` in this repository (WASM core embedded, no server,
  no network).
- **Windows**: build from source (below), then double-click
  `mri-gui.exe`. It serves the interactive UI on 127.0.0.1 and opens
  your browser. Fully offline. Close the console window to stop it.
  (Prebuilt executables are not in this repository.)
- **CLI**: `mri validate` (79 physics anchors), `mri presets`,
  `mri sim t2-se` (also `t1-se`, `flair`, `stir`, `gre-t2star`, `tof`,
  `dwi-b1000`, `bssfp`, `phase-contrast`, `post-gd`, `radial`, `spiral`,
  `sense-r3`, `dti`, `epi`, `dixon`, `t2-map`, `grappa-r3`, `cs-r4`,
  `tractography`, `slab-3d`, `mrf`, `mrs-tumor`, `crossing`, `pnp-r4`,
  `dce`, `fmri`, `qsm`, `cardiac`, `cest`, `lowfield`, `c13`, `fus`,
  `artifacts`),
  `mri tissues 3` (relaxometry table at 3 T).

## What you can do

- Six sequences: spin echo, GRE/SPGR, inversion recovery (FLAIR/STIR),
  diffusion DWI, bSSFP, phase contrast. Presets for the classic
  weightings plus an artifact demo.
- Watch k-space being acquired centre-first: contrast appears before
  detail. Mask the k-space radius to see blur vs ringing trade-offs.
- Bloch vector animation with the ensemble FID / spin-echo signal curve
  and a sequence diagram that follows TR/TE/TI/flip/b-value.
- Artifacts from the acquisition model itself: motion ghosts, R-fold
  aliasing, partial Fourier, Gibbs ringing, chemical shift (fat
  displacement in pixels), metal susceptibility dropout, B0 banding
  in bSSFP, flow void vs inflow enhancement, velocity wrap in PC.
- Field strength 0.55/1.5/3/7 T: T1 lengthening, SNR, chemical shift
  and susceptibility scaling, SAR proxy.
- Four phantoms: brain (tumor + acute infarct), knee, resolution grid,
  abdomen. Click any voxel to probe its tissue and load it into the
  Bloch view.
- Radial/spiral trajectories with gridding recon, SENSE parallel
  imaging with g-factor, diffusion tensor (FA/ADC maps, gradient
  direction), EPI distortion/ghost, Dixon fat-water separation,
  T1/T2/ADC relaxometry fitting, and a protocol-challenge game mode.
- GRAPPA kernel calibration, tractography streamlines, compressed
  sensing (variable-density + FISTA wavelet), multi-slice crosstalk
  and 3D slab excitation.
- MR fingerprinting dictionary matching (full EPG, toggleable simple model), MRS spectroscopy with
  J-modulated lactate, crossing-fibre tractography, plug-and-play
  denoiser-prior recon, ASL/DCE perfusion, fMRI BOLD t-maps.
- QSM susceptibility mapping, cardiac cine/tagging/EF, CEST/MT
  Z-spectrum, low-field trade-offs, hyperpolarized 13C kinetics,
  MRgFUS thermometry and thermal dose.

## Build from source

Needs Rust (https://rustup.rs). No crates, fully offline after toolchain.

```
cargo build --release            # CLI + GUI for your OS
cargo test --release             # physics tests
./build-wasm.sh                  # WASM core + single-file web/index.html
build-windows.bat                # Windows executables (on Windows)
```

Cross-building the Windows executables from Linux uses the
`x86_64-pc-windows-gnu` target.

## Layout

- `src/bloch.rs` — exact Bloch rotations/relaxation, ensemble T2*
- `src/phantom.rs` — procedural phantoms + tissue relaxometry table
- `src/fft.rs` — radix-2 FFT, k-space conventions
- `src/lib.rs` — sequence signal equations, acquisition model,
  reconstruction, stats, contrast curves, validation anchors
- `src/wasm.rs` — hand-written WASM exports (26 f64 params in, flat
  f64 buffer out; layout documented in `flatten`)
- `src/ui.html` — the whole interactive UI (dual WASM / desktop API)
- `docs/MODEL.md` — equations, anchors, known simplifications
- `docs/DECISIONS.md` — numbered decision log
