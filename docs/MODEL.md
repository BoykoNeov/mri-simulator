# MRI simulator — model document

Educational simulator, not for diagnosis. One zero-crate Rust core
(`src/lib.rs`, `src/bloch.rs`, `src/phantom.rs`, `src/fft.rs`) powers the
CLI, the Windows GUI executable and the browser build (WASM), so all
surfaces run identical physics.

## The chain being simulated

```
B0 + RF pulses + gradients
  -> Bloch equations per tissue (T1, T2, T2*, PD, ADC, flow)
  -> per-voxel complex signal for the chosen sequence
  -> fat displaced along readout by chemical shift
  -> FFT to k-space
  -> acquisition effects: undersampling, partial Fourier, centric line
     order, radius mask, motion phase errors, k-space noise
  -> inverse FFT reconstruction (magnitude + phase)
```

The Bloch panel simulates individual spins exactly: every step is the
closed-form rotation about the effective field plus exact exponential
relaxation, so there is no integrator error. The ensemble curve adds a
Lorentzian spread of off-resonance frequencies chosen so the FID decays
with T2* while each spin keeps its true T2 — which is why the spin echo
refocuses to exp(-TE/T2) even when the FID has decayed with T2*.

## Equations

Rotating frame at the Larmor frequency f0 = (gamma/2pi) B0,
gamma/2pi = 42.577478518 MHz/T for 1H.

- Relaxation: Mxy(t) = Mxy(0) exp(-t/T2); Mz(t) = M0 - (M0-Mz(0)) exp(-t/T1).
- Spin echo: S = PD (1-exp(-TR/T1)) exp(-TE/T2). The 180 pulse refocuses
  static off-resonance, so no B0 phase and no T2* decay at the echo.
- Inversion recovery: S = PD |1 - 2exp(-TI/T1) + exp(-TR/T1)| exp(-TE/T2).
  Null at TI = T1 ln(2/(1+exp(-TR/T1))) — the finite-TR form matters:
  CSF (T1 4000 ms) nulls at TI 2372 ms for TR 9000 (FLAIR), not at the
  textbook long-TR value 2773 ms. Fat (T1 280) nulls near 180-194 ms (STIR).
- SPGR/GRE steady state: S = PD sin(a) (1-E1)/(1-cos(a) E1) exp(-TE/T2*),
  E1 = exp(-TR/T1). Maximum at the Ernst angle cos(a) = E1.
- bSSFP: the exact Freeman-Hill steady state for any T1, T2, TR, flip and
  off-resonance, evaluated at TE. On resonance with TR << T2 it reduces to
  PD sin(a) / (1 + r - (r-1) cos(a)), r = T1/T2. Bands at df = 1/(2 TR)
  come out of the solution; fat is evaluated at its own offset.
- DWI: S = S_SE exp(-b * ADC) (Stejskal-Tanner). ADC in 1e-3 mm2/s:
  CSF 3.0, WM 0.80, acute infarct 0.45 — at b=1000 the infarct keeps
  12.8x more signal than CSF.
- Phase contrast: phase = pi * v / VENC (bipolar gradient first moment);
  |v| > VENC wraps (aliasing in velocity).
- Chemical shift: fat is 3.5 ppm below water = 224 Hz at 1.5 T, 447 Hz
  at 3 T. Displacement in pixels = Hz / receiver bandwidth per pixel.
  Implemented with the Fourier shift theorem on the fat-only image, so
  fractional-pixel shifts and the resulting edge pile-up are exact.
  Fat-water phase at TE (in/opposed phase, period 4.47 ms at 1.5 T) is
  applied for gradient-echo sequences; the spin-echo 180 refocuses it.
- Flow: inflow enhancement blends saturated SPGR signal toward the
  fully-relaxed value by the fresh-spin fraction v*TR/slice; spin-echo
  flow void removes spins that leave the slice between 90 and 180.
- Gadolinium: 1/T1' = 1/T1 + r1 C, r1 = 4.5 L/mmol/s, C proportional to
  dose and tissue uptake (enhancing rim, vessels, kidney cortex).
- Field strength: T1 scales as (B0/1.5)^0.35 (fat 0.15, CSF 0.10),
  T2 ~ (B0/1.5)^-0.05, T2* ~ (B0/1.5)^-0.18; SNR ~ B0; chemical shift
  and susceptibility scale linearly with B0; SAR proxy ~ B0^2.

## k-space and artifacts (all emergent, none painted on)

- Reconstruction is a plain inverse FFT of the acquired (masked, noisy,
  motion-corrupted) k-space. Aliasing from R-fold undersampling,
  Gibbs ringing from truncation (overshoot 9.0% at a step edge, anchor
  8.95%), partial-Fourier blur, and motion ghosts along the
  phase-encode direction all arise from the acquisition model itself.
- Centric acquisition order (centre lines first) is the teaching mode:
  contrast is set by the centre of k-space, detail by the periphery.
- Motion: per-line phase/amplitude errors plus periodic spikes.
- Metal: B0 field of a magnetised sphere, 60 ppm (a/r)^3 (3cos^2 - 1).
  It drives GRE phase and dephasing, and signal-conserving displacement
  along the readout by df / (bandwidth per pixel). The spin echo refocuses
  the dephasing but not the displacement.
- B0 inhomogeneity map: smooth shim residual plus frontal-sinus and
  ear-canal susceptibility lobes; drives GRE phase, T2* shortening and
  bSSFP banding.
- Noise: complex Gaussian in k-space, seeded (reproducible).
  SNR ~ B0 * voxel area * sqrt(measured lines * NEX / BW). At fixed FOV a
  2x matrix therefore costs a factor 2^1.5.
- Partial Fourier keeps the stated fraction of lines. With no other
  acceleration the rest is rebuilt by POCS with a low-resolution phase.
- FOV smaller than the object wraps anatomy periodically, as a scanner
  folds signal from outside the FOV.

## Turbo spin echo

One 90 degree pulse, then ETL refocusing pulses ESP apart (CPMG phase, the
first at 90 + angle/2). Extended phase graphs give every echo amplitude, so
angles below 180 degrees mix in stimulated echoes, and give the Mz left at the
end of the train, from which the steady state follows.

- Effective TE = the echo placed on the k-space centre. All other lines are
  weighted by their own echo, separately for every tissue, which produces T2
  blurring (early echo at the centre) or slight edge enhancement (late echo).
- SAR sums flip^2 over the whole train. ESP is at least 1/bandwidth + 3 ms,
  and the train must fit into TR (after TI for IR).
- Fat: apparent T2 rises from the table value toward 130 ms as ESP shrinks,
  with the factor 1 - sinc(2 pi J ESP), J = 7 Hz. The mechanism (J-coupling
  suppressed by closely spaced pulses) is established; the size is illustrative.
- Not modelled: echoes carried between TRs by striped Mz (0.2% of M0 at TR 600,
  120 degrees; an anchor bounds it), MT from the pulse train, diffusion between
  echoes, and echo weighting on radial and spiral trajectories.
- ETL 1 keeps the textbook PD (1-E1) E2, which ignores that the single 180
  inverts the Mz regrown before it (about 2% at TR 500, TE 15).

## Phantoms

Procedural axial brain (scalp fat, skull, cortex ribbon with gyri,
ventricles, deep nuclei, rim-enhancing tumor with edema, acute infarct,
carotid/MCA/basilar/sinus vessels, frontal sinus), left knee
(femur/tibia marrow, cartilage, menisci, cruciate and collateral ligaments,
patella, fibula, popliteal artery, marrow edema),
ACR-style resolution grid (bar groups, point sources, low-contrast
disks), axial abdomen (liver + lesion, spleen, kidneys, aorta/IVC,
vertebra, bowel gas). Each voxel carries tissue class, B0 offset, flow
velocity, gadolinium uptake and fat fraction.

Tissue values at 1.5 T are representative literature numbers
(Stanisz et al. 2005 and standard relaxometry tables); see
`mri tissues [B0]`. Real values vary with age, region and sequence.

## 3D head, 3D knee and slices

`brain3` in `src/phantom.rs` describes the head as solids in head axes (x to
the patient's left, y to the back, z up; 1 unit = 120 mm). Axial, sagittal
and coronal slices are cuts of that one object, so flow and fibre
directions are vectors projected on the slice. The cut at z = 0 is the
composite reference slice of earlier versions.

`knee3` does the same for a left knee; its reference slice is the sagittal
one at x = 0, on the inner wall of the medial condyle. The joint midline is
16 mm lateral to it. The knee is drawn about 1.7 times life size to fill the
field of view, so distances and partial volume are not those of a real knee.

Each voxel is the complex sum of 3-15 samples through the slice, weighted by
the RF profile (2D) or a box (3D partitions). Noise scales as 1/thickness, and
inflow and washout use the same thickness.

## Scan time and SAR (proxies)

SE/IR fill ETL k-space lines per TR in whole shots (ETL 1 = conventional); DWI assumes
single-shot EPI (one TR per direction set); GRE/bSSFP/PC fill one
k-space line per TR. Lines are the ones really measured, so partial
Fourier and GRAPPA calibration lines count. SAR is a relative proxy
~ B0^2 * sum(flip^2) / TR over the pulses, not a safety calculation.

## Deliberate simplifications (known biases)

- Hard (instantaneous) RF pulses in the images; the slice profile only
  enters through crosstalk and as the weighting of the through-slice average, and MT only through the CEST lab.
- Single fat peak (real fat has several).
- SENSE and GRAPPA use smooth analytic coils with no coil noise correlation.
- No eddy currents. White-matter fibre directions are a stylised in-plane
  field; there is no measured tensor acquisition.
- The 3D head is stylised, not an atlas: smooth solids, a flat tentorium,
  no optic nerves, sinuses or individual gyri. The knee has
  no patellar tendon, a straight artery and a tapered tibia. Grid and abdomen are 2D
  (stacks deform them). Tissue maps and probes show the middle of the slice.
- Through-plane flow only; no cardiac/respiratory
  gating, no pulsatility.
- Relaxation is mono-exponential per tissue (no multi-component T2,
  no exchange); T2* local model is a first-order gradient approximation.
- Signal equations are steady-state closed forms, not a full
  Bloch simulation of every voxel through every TR (the Bloch panel
  does the full spin simulation for the probe tissue).

## Validation anchors

`mri validate` checks 107 anchors and prints what kind of evidence each is:

- **analytic** (42): the simulator against a textbook formula or an exact
  identity, e.g. Larmor frequency, inversion nulls, FFT and Parseval,
  bSSFP optimum, direct saturation.
- **independent** (27): against a second numerical method, or recovery of a
  value put into the simulated data. `src/reference.rs` holds matrix-exponential
  time propagation for CEST, an RK4 solution for hyperpolarized 13C and
  a closed form for the CEM43 thermal dose, and isochromats for turbo spin echo.
- **trend** (22): "A beats B" as an inequality with a stated margin.
- **regression** (16): a stored earlier result or an input constant. It
  catches unintended changes; it is not evidence that the physics is right.

Every tolerance is at most 5% of its target, enforced by a test. The independent
solvers share the model's equations and parameters, so they confirm
the solution, not the choice of pool sizes, rates or tissue values.
Rerun after any physics change. (Anchor counts quoted below are historical.)

## v0.2 additions

- **Trajectories**: radial (golden-angle spokes, Nyquist pi*N/2) and
  spiral (Archimedean interleaves) sampling with iterative CG
  reconstruction on density-weighted normal equations (v0.4.1;
  earlier gridding+prescan had a DC-pedestal bug, see D30).
  Undersampling gives streaks/swirl instead of fold-over; motion
  spreads as streaks. R=1 rel RMSE vs Cartesian ~0.07 at 128.
- **SENSE**: 8-coil sensitivity model, per-coil R-fold undersampling,
  least-squares unfolding, g-factor map statistic
  g = sqrt([ (S^H S)^-1 ]_kk (S^H S)_kk ) >= 1. Noiseless R=2/R=3
  unaliasing is essentially exact (anchor); noise amplification
  sqrt(R)*g emerges from per-coil k-space noise.
- **DTI**: tensor eigenvalues lambda1 = ADC(1+2a), lambda_perp =
  ADC(1-a) with FA^2 = 3a^2/(1+2a^2); WM FA 0.75 gives
  lambda = (1.68, 0.36, 0.36) x1e-3 mm2/s. Signal exp(-b g^T D g).
- **EPI**: distortion shift = df * T_acq pixels along phase-encode
  (PE bandwidth/pixel = 1/T_acq, T_acq = N * echo spacing, spacing
  from receiver bandwidth), fat displaced along the same axis, T2* echo-train apodisation, Nyquist ghost
  tan(phi/2) for alternating-line phase error phi = 0.22 rad.
- **Dixon**: two-point in/opposed-phase separation with shim-only
  field-map estimate; exact when the field map is exact (anchor),
  leakage/swaps near metal where it is not.
- **Relaxometry**: simulated T2/T1/ADC mapping acquisitions fitted by
  least squares; noiseless recovery <1% (anchors), error grows with
  the noise slider.
- **Game mode**: protocol challenges scored in the UI from core stats
  (CNR, scan time, SAR proxy, artifact metrics, g-factor).

Anchor count is now 45 (`mri validate`).

## v0.3 additions

- **GRAPPA**: ACS-calibrated k-space kernel (8 coils x 5 kx x 2 ky
  sources), Tikhonov least squares, missing-line synthesis,
  sensitivity-weighted combine. Noiseless R=3 alias metric 0.026
  (anchor); kernel error grows with noise.
- **Tractography**: RK2 streamlines in the principal-eigenvector
  field, DTI colour convention in the UI (red left-right, green
  up-down, blue diagonal). ~139 streamlines, mean 29 px at 128 matrix
  on the brain phantom.
- **Compressed sensing**: variable-density random sampling + FISTA
  Haar-wavelet thresholding (100 iterations, data consistency).
- **Slice excitation**: sinc-pulse profile, crosstalk vs gap
  (12% at zero gap falling with gap), 2D packages vs TR, 3D slab
  sqrt(Nz) SNR at Nz scan-time cost.

Anchor count is now 53 (`mri validate`).

## v0.4 additions

- **MRF**: pseudo-random schedule + dictionary matching (see D24).
- **MRS**: peak model with J-modulated lactate (D25).
- **Crossing fibres**: two-tensor tractography zones (D26).
- **Plug-and-play**: denoiser-prior iterative recon (D27).
- **Perfusion**: ASL CBF + DCE Tofts kinetics (D28).
- **fMRI BOLD**: HRF block design, t-map, motion confounds (D29).

Anchor count is now 68 (`mri validate`).

## v0.5 additions

- **QSM** dipole inversion (TKD), **cardiac** cine/tagging/EF,
  **CEST/MT** Z-spectrum, **low-field** SNR/time/SAR trade-offs,
  **hyperpolarized 13C** kinetics, **MRgFUS** PRF thermometry +
  CEM43 dose. See D31-D36.

## v0.6 addition

- **MRF full EPG** with toggleable simple model (D37); EPG validated
  against isochromat ensemble, RMS ~0.

## v0.7 addition

- **CEST Bloch-McConnell** multi-pool exchange, toggleable simple
  model (D38); MTRasym B0-dependent, no-exchange control zero.

## v0.8 addition

- **Multi-slice volume** stack with through-plane anatomy (D39).

Anchor count is now 90 (`mri validate`).

## v0.10 revision

Corrections found by checking the model against independent solutions
(`tests/science.rs`: naive DFT, brute-force pulse-by-pulse bSSFP and
spoiled GRE, mask densities, noise propagation, conservation of signal):

- bSSFP exact, metal field physical, partial Fourier fraction and
  recovery, noise law, SAR sum over pulses, measured-line scan time and
  EPI fat shift as described above.
- Spiral at R=1 is critically sampled (it was about 6x oversampled, so
  undersampling had no visible effect). SENSE image noise is g*sqrt(R).
- Phase contrast reports velocity phase only: the static phase cancels in
  the two-polarity subtraction.
- IR: TI is limited to what fits in TR. Gadolinium also shortens T2/T2*
  (r2 = 5.5 L/mmol/s).
- MRS linewidth widens with poorer shim; the lactate doublet is split by
  J = 7 Hz at every field; peak area is independent of linewidth.
- fMRI: every gray-matter voxel has its own AR(1) time series and t-test,
  so false positives and lost activation are real statistics.
- Cardiac: wall area is conserved, tags follow the exact incompressible
  motion, strain is the mid-wall value (about -25% at EF 62%).
- QSM iron and calcification sources exist in the brain phantom only.
- White-matter fibre orientation is continuous and left-right symmetric.

## v0.10.1 revision

- CEST MTRasym is evaluated at exactly +-3.5 ppm; it used the nearest plotted
  point (3.54 ppm). Tumor at 3 T: 5.31 -> 5.37%.
- The 13C lactate/pyruvate area uses the trapezoid rule; the rectangle sum
  read 3-6% low. Tumor: 1.29 -> 1.36.
