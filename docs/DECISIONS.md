# Decision log

- D1. One zero-crate Rust core for CLI, Windows GUI and browser WASM
  (hand-written `extern "C"` exports, no wasm-bindgen), same pattern as
  the Black Sea and semiconductor simulators. No parallel JS physics.
- D2. Bloch steps are exact (Rodrigues rotation + exact exponential
  relaxation), not Euler/RK integration. Anchors like the inversion
  null and spin-echo refocusing then hold to numerical precision.
- D3. Ensemble T2* dephasing uses deterministic Lorentzian quantiles of
  off-resonance frequency, whose characteristic function is exactly
  exp(-t/T2'), so FID decay and echo refocusing are both exact and
  reproducible without RNG.
- D4. Per-voxel image signal uses Bloch steady-state closed forms
  (SE/IR/SPGR/bSSFP/DWI/PC), while the Bloch panel runs the full spin
  simulation. Full per-voxel Bloch through all TRs would cost orders
  of magnitude more for the same steady state.
- D5. Artifacts are emergent from the acquisition model (k-space mask,
  per-line motion phase, k-space noise, Fourier-shift chemical shift,
  dipole B0 map), never painted onto the reconstructed image. Gibbs,
  aliasing and ghosts therefore have correct magnitude and direction.
- D6. Fat is simulated as a separate complex image so chemical-shift
  displacement (fractional pixels, via Fourier shift theorem) and
  fat-water phase at TE are both physical; fat saturation scales the
  fat image before displacement.
- D7. Finite-TR inversion null TI = T1 ln(2/(1+exp(-TR/T1))) is used in
  the header stats; the long-TR T1 ln2 value misleads for FLAIR
  (2773 ms vs the real 2372 ms at TR 9000).
- D8. Noise is seeded complex Gaussian in k-space (reproducible runs);
  sigma scaling with B0/voxel/BW/NEX is a documented proxy, normalised
  to WM SNR ~40-100 at default settings.
- D9. Scan-time proxy: SE/IR as turbo spin echo (ETL 12), DWI as
  single-shot EPI, GRE/bSSFP/PC one line per TR. Conventional
  single-echo SE timing (TR x Nphase) would report 8-19 min scans
  that no modern protocol uses.
- D10. Undersampling shows raw zero-fill fold-over; parallel imaging
  reconstruction (SENSE/GRAPPA) is a future expansion, not faked.
  g-factor reported as sqrt(R) proxy.
- D11. Phantoms are procedural with per-voxel B0/flow/Gd-uptake/
  fat-fraction maps, radiological convention, frontal at top.
  Pathology (rim-enhancing tumor, acute infarct, marrow edema, liver
  lesion) is placed to make each sequence's teaching point visible.
- D12. Matrix 64/128/256 (radix-2 FFT). 256 is the desktop/quality
  mode; 128 default keeps slider interaction immediate in WASM.

## v0.2.0 expansions (all seven, in order)

- D13. Radial/spiral trajectories sample the Cartesian k-space by
  bilinear interpolation and reconstruct by density-compensated
  gridding (triangular kernel, weight ~ |k|), with a constant-image
  prescan calibration so mean brightness is preserved. Golden-angle
  spoke order keeps partial acquisitions uniform. Streaks (radial) and
  swirl blur (spiral) emerge from undersampling; motion becomes streaks
  instead of coherent ghosts. Known bias: spiral mean signal +14% at
  64 matrix from approximate density compensation.
- D14. SENSE parallel imaging: 8 simulated coils (smooth magnitude +
  phase sensitivities, sum |sens|^2 = 1), per-coil undersampled
  acquisition with independent noise, least-squares unfolding of folded
  pixel groups, exact g-factor from the normal-equations inverse.
  GRAPPA not modelled; SENSE shows the same g-factor physics.
- D15. Diffusion tensor: cylindrically symmetric tensor per voxel
  (FA + fibre direction; stylised tract orientation field in brain WM:
  callosal left-right, capsule vertical). DWI signal uses apparent ADC
  g^T D g along the chosen gradient direction. ADC/FA maps exported.
  No tractography yet.
- D16. EPI readout: geometric distortion warp along phase-encode by
  df * T_acq pixels, T2* apodisation across the echo train (PE blur),
  alternating-line phase error 0.22 rad giving a Nyquist ghost replica
  at FOV/2 with amplitude tan(phi/2) ~ 11%.
- D17. Two-point Dixon: in/opposed-phase echoes synthesised from the
  true water/fat images with B0 phase; separation uses a shim-only
  field-map estimate, so metal/shim error causes leakage and swaps
  exactly where the estimate is wrong. Error metric is magnitude-based.
- D18. Relaxometry mapping: multi-echo T2 / IR T1 / multi-b ADC
  acquisitions simulated for the probe tissue at the current noise
  level and fitted by grid + golden-section search with exact linear
  amplitude. Fit error therefore grows honestly with noise.
- D19. Protocol-challenge game mode lives in the UI presentation layer
  (scoring from core header stats); no game logic in the physics core.

## v0.3.0 expansions (in order)

- D20. GRAPPA: kernel calibrated by least squares on ACS centre lines
  (|ky| < 16), sources = 8 coils x 5 kx offsets x 2 nearest acquired
  ky lines, Tikhonov-regularised normal equations shared across target
  coils. Missing lines synthesised in k-space; sensitivity-weighted
  coil combine. Kernel calibration error reported (rises with noise,
  as in reality). SENSE (image-domain) and GRAPPA (k-space) now sit
  side by side for comparison.
- D21. Tractography: deterministic RK2 streamlines through the tensor
  principal-eigenvector field, doubled-angle interpolation, seeds in
  WM, stop at FA < 0.25 or non-WM. Single-tensor model: crossing
  fibres are not resolved (documented in UI).
- D22. Compressed sensing: variable-density random k-space mask
  (centre fully sampled), FISTA with Haar-wavelet soft-thresholding
  and exact data consistency, 100 iterations. Lambda scales with
  sqrt(R) and image magnitude. Alias metric at R=4 roughly halves
  vs zero-fill; residual error is the honest CS failure mode
  (staircase/texture loss), not hidden.
- D23. Slice excitation: windowed-sinc RF profile (TBW 4, small-tip
  FT), FWHM ~0.95 thickness units. 2D multi-slice: crosstalk overlap
  integral vs gap, adjacent-slice saturation factor, packages =
  ceil(slices / floor(TR/70ms)) multiplying scan time. 3D slab:
  SNR factor sqrt(Nz), scan time x Nz, slab profile factor 0.95.

## v0.4.0 expansions (all six, in order)

- D24. MR fingerprinting: 200-TR pseudo-random flip/TR schedule with
  inversion preparation; spoiled-GRE Mz recurrence plus a FISP-like
  coherent-pathway term sin^2(a/2)exp(-TR/T2) for T2 sensitivity
  (full EPG not modelled). Dictionary ~1.5k entries over log T1/T2
  grids, normalised dot-product matching. WM recovery T1 1.6%,
  T2 9.6% noiseless (grid resolution + degeneracy, stated).
- D25. MRS: Lorentzian peak model (NAA/Cr/Cho/Lac doublet/Lip/mI/
  residual water), tissue-dependent amplitudes, lactate J-modulation
  cos(pi*J*TE) inverting at TE 144 ms, linewidth from shim/field.
  Phenomenological amplitudes, exact J-modulation and ppm positions.
- D26. Crossing fibres: two-tensor zones (centrum semiovale);
  single-tensor mode averages populations into a wrong diagonal,
  two-tensor mode lets streamlines keep their incoming direction.
- D27. Plug-and-play recon: variable-density sampling, 25 iterations
  of data-consistency + edge-preserving bilateral denoiser prior.
  Not a learned network; lesion-smoothing risk at high R documented.
- D28. Perfusion: ASL CBF map by tissue (GM 62, WM 24, tumor 85,
  infarct 9 ml/100g/min, flow-scaled); DCE gamma-variate AIF +
  Tofts model, Ktrans grid-fit (ve fixed) recovering truth <1%
  noiseless.
- D29. fMRI: block design, double-gamma HRF convolution, posterior
  GM activation, correlation t-map with autocorrelation-reduced DOF;
  motion spikes + noise degrade t (anchor: t drops ~3.8 at motion 0.9).

- D30. Trajectory recon fixed properly (v0.4.1, supersedes D13's
  gridding+prescan): audit found DC overweighting (every spoke through
  k=0) produced a pedestal, crushed contrast (max 0.26 vs 0.83), and
  made undersampling invisible, while mean-preservation anchors passed.
  Recon is now iterative CG on density-weighted normal equations
  (A^H W A + lambda I)x = A^H W b, exact bilinear sampling/splat adjoint
  pair, 60 iterations. Radial/spiral R=1 rel RMSE vs Cartesian
  0.069/0.075 at 128, max ratio 0.93, R=4 RMSE worse by 0.13 — new
  regression anchors. Alias metric now also reported for trajectory
  and recon modes at R=1.

## v0.5.0 expansions (all six, in order)

- D31. QSM: susceptibility distribution (WM -20 ppb myelin, iron nuclei
  +120, calcification -150, deoxy blood +80), forward field via dipole
  kernel D(k)=1/3-ky^2/k^2, TKD inversion (threshold 0.15). Recovered
  iron +109, calc -140, WM -23 ppb; cone streaking emerges.
- D32. Cardiac: short-axis cine, phase-dependent contraction/wall
  thickening, tagging grid in material coordinates, Simpson-calibrated
  volumes (EDV ~142 ml, EF 62%), arrhythmia (motion) corrupts EF.
- D33. CEST/MT: Z-spectrum Lorentzian pools (direct, broad MT, amide
  3.5 ppm tumor-elevated, NOE -3.5); MTRasym tumor exceeds WM by
  ~3.5 points. Phenomenological amplitudes.
- D34. Low-field trade-offs always computed from B0: SNR ~ B0,
  time-to-match-SNR ~ 1/B0^2 (7.4x at 0.55T), SAR ~ B0^2,
  chemical shift Hz linear in B0.
- D35. Hyperpolarized 13C: analytic two-pool pyruvate->lactate
  kinetics with T1 decay + flip depletion; tumor AUC ratio ~5x WM.
- D36. MRgFUS: Gaussian focal heating to 61C, PRF thermometry phase
  (-0.01 ppm/C), CEM43 thermal dose integral (>>240 min ablation
  threshold at peak temperature).

## v0.6.0 — full EPG MRF + toggleable model fidelity

- D37. MR fingerprinting signal model is now full extended phase
  graphs (configuration states F_k/F~_k/Z_k, RF rotation matrix,
  relaxation, unbalanced-gradient shift incl. F_0 <- conj(F~_1)).
  Validated against a brute-force isochromat ensemble (720 spins,
  uniform 2pi dephasing/TR): RMS difference ~0. The v0.4 simple
  model (Mz recurrence + phenomenological coherent term) is kept
  as a toggleable alternative (mrf_model 0=simple, 1=EPG default;
  UI select in the MRF panel) so simple vs realistic models can be
  switched back and forth — pattern for future fidelity toggles.
  Simple-vs-EPG fingerprint RMS (WM) 0.045: the approximation was
  materially wrong in signal shape even though dictionary recovery
  looked similar. Dictionary matching is now complex (complex
  amplitude solved exactly); display shows -Im(F_0).

## v0.7.0 — Bloch-McConnell CEST + toggle

- D38. CEST Z-spectrum now Bloch-McConnell by default: steady state
  of coupled Bloch equations for water + amide (+3.5 ppm) +
  semisolid MT (T2 ~10 us) + NOE (-3.5 ppm) pools under CW
  saturation B1=1.5 uT, 12x12 linear solve per offset, exchange
  with detailed balance. MTRasym emerges: tumor 2.0% at 1.5T,
  5.3% at 3T (WM 0.5/1.3%); no-exchange control MTRasym = 0.
  Simple Lorentzian-sum model kept toggleable (cest_model,
  default BM) per Boyko's fidelity-toggle directive. Measured
  simple-vs-BM Z-spectrum RMS 0.43 (tumor, 1.5T): the simple
  model badly underestimates direct+MT saturation depth.

## v0.8.0 — Multi-slice volume viewer

- D39. Slices > 1 now builds a real stack: full simulation per
  slice at 64 matrix (cap 16), anatomy varying through-plane
  (phantom_at_z: shrink toward poles + drift, z=0 reference).
  Volume block appended to flat output (16x64x64), count in
  stats4[23]. UI scrubber renders stored slices without
  re-simulating; spacing 5 mm x (1+gap). Pole/center mean signal
  0.64. Caveat: stack slices at 64 matrix regardless of main
  matrix; through-plane anatomy is a smooth deformation of the
  2D phantom, not a true 3D phantom.

## v0.9.0 — Guided tour

- D40. 12-step guided tour (UI only): each step applies a preset
  or parameter set through the shared applyPreset path, scrolls
  to and highlights the relevant panel. Steps: k-space centre/
  edges, T1/T2, FLAIR, aliasing, SENSE, motion, Dixon swap, DWI,
  MRF toggle, CEST B0, slice stack, QSM + game pointer.

## v0.10.0 — Physics audit, speed, interface

- D41. Shortcuts replaced by exact forms where one exists (bSSFP,
  metal dipole, tag motion); see MODEL.md "v0.10 revision". New
  `tests/science.rs` compares against brute force, not against
  numbers produced by the model itself.
- D42. Speed: planned FFT with precomputed twiddles, precomputed
  gridding stencils, cached MRF dictionary, recursive Tofts. No
  change of method.
- D43. The WASM core runs in a Blob worker, one run at a time with the
  latest parameters winning; it falls back to the page thread if
  workers are blocked. The desktop API now returns raw little-endian
  f64 instead of JSON rounded to 5 decimals.
- D44. The twelve advanced panels became one Labs panel with tabs.
  Opening a lab runs its module and stops the others. Maps that need
  a module switch it on (they used to show an empty map).
- D45. One colour per tissue in the map, the probe and the curves,
  from a palette checked for colour-vision separation.
- D46. TR, TE, TI and bandwidth sliders are logarithmic as intended.
  A parsing slip had made them linear 0-1000, so TR stopped at 1000 ms.
- D47. "Artifact rescue" ghost limit 0.25 -> 0.35: the corrected motion
  metric put the hinted solution (radial/spiral) just over the old one.
- D48. `cdylib` is requested by build-wasm.sh, not Cargo.toml: having it
  there made `cargo test` and `cargo build` overwrite the same
  libmri.rlib, which broke linking at random.

## v0.10.1 — Honest validation anchors

- D49. Anchors carry a kind (analytic, independent, trend, regression) and
  either a tight tolerance or a real inequality. Before, 35 of 90 allowed
  25% error or more and some passed at zero. Tests now cap tolerances at 5%.
- D50. `src/reference.rs` solves CEST, 13C and thermal dose by other methods.
  This exposed two readout errors (CEST offset, 13C area), now fixed.
- D51. The fMRI motion anchor changes motion only; it also raised noise before.

## v0.11.0 — Turbo spin echo, GitHub checks

- D52. SE and IR run a real echo train (`src/tse.rs`) when ETL > 1. Before,
  scan time assumed 12 echoes (D9) while the image was a single-echo spin
  echo. ETL 1 is now a true conventional spin echo, one line per TR. The
  core defaults to ETL 1, the interface to ETL 12 x 9.5 ms.
- D53. Effective TE is the echo nearest the requested TE; the interface says
  so when TE lies outside the train. Echo-to-line order is centric or
  linear, whichever puts the jump between first and last echo farther out.
- D54. Blur is computed per tissue: each relaxation group has its own
  k-space, weighted line by line. Checked against acquiring every line from
  the object as it is at that echo.
- D55. The brute-force isochromat check exposed an error in the first
  version: magnetisation regrown during a train with pulses below 180
  degrees feeds back into Mz. It is now carried through the EPG.
- D56. Fat's T2 lengthening in a train follows the J-coupling mechanism, but
  its size is illustrative: no measured fat T2 against echo spacing was found.
- D57. CI rebuilds index.html and compares it byte for byte; the toolchain
  is pinned to make that possible.

## v0.12.0 — 3D head, slice planes, slice thickness

- D58. The brain is a 3D object (`brain3`); any axial, sagittal or coronal
  slice is a cut of it. This replaces the shrink-and-drift stack of D39 for
  the brain. Knee, grid and abdomen stay 2D and keep the old stack.
- D59. The cut at z = 0 equals the former 2D brain exactly: with averaging
  switched off, images from seven brain protocols match v0.11.0 bit for bit.
- D60. A slice averages through its thickness. At the default 5 mm this changes
  the brain images by 3-6% (RMS) against v0.11.0, mostly at slanted edges. The PnP
  alias regression value moved from 0.1920 to 0.1856 for this reason only.
- D61. A 6 mm enhancing nodule sits 36 mm above the centre, so thickness has a
  visible cost. Its contrast at 20 mm matches the profile-weighted fraction
  of the slice it fills.
- D62. Stack slices lie at their true positions, up to 24. The "pole/centre
  mean" regression anchor is gone; an end slice is now checked against a
  single scan at its position.
- D63. Turbo spin echo keeps one water image per tissue group instead of one
  group per voxel, because a voxel can now hold several tissues.
- D64. The QSM sources exist on axial slices near the centre only.

## v0.13.0 — 3D knee

- D65. The knee is a 3D object (`knee3`) like the brain, in any plane. Its
  reference slice equals the former 2D knee exactly; with averaging off,
  images from six protocols match v0.12.0 bit for bit.
- D66. The dark band on that slice was called the ACL, but it runs down and
  back, which is the course of the PCL. It is now the PCL, and a real ACL
  (down and forward, from the lateral condyle) lies in the slices beside it.
- D67. The vessel dot on the reference slice flows across it. It is kept as
  a side branch of a vertical popliteal artery.
- D68. The knee's home plane is sagittal. Links that name the knee but no
  plane (all links before this version) open there.
