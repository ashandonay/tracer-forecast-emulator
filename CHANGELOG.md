# Changelog

What each version of `tracer_forecast_emulator` changes for someone using the
package, newest first. Versions follow [Semantic Versioning](https://semver.org);
`AGENTS.md` (Versioning) says what each bump means here. The version itself
lives in `pyproject.toml`.

Each entry lists its changes under **Added**, **Changed**, **Fixed** and
**Removed** (whichever apply), and always ends with a **Labels** line. That line
says whether forecast outputs, and so the training labels, changed. If they did,
it names the analyses and quantities affected and whether existing datasets and
emulators need regenerating.

The reasoning behind pipeline choices is not recorded here: comments explain
the code as it is, and PR descriptions hold the reasons for each change.

## [0.8.2] - 2026-12-29

### Added

- `survey/nersc_make_tables.py` builds a release's n(z), density and FKP-moment
  tables, and the kernel job lists, straight from its LSS catalogs. It needs only
  numpy and fitsio, takes the catalog folder and the BGS sample as arguments, and
  measures the footprint area from the randoms. On the DR1 catalogs it reproduces
  the vendored tables.
- `survey/nersc_make_window_ffts.py` reduces the randoms to the window FFTs the thecov
  kernels are computed from, in minutes, and `bao/thecov_kernels.py --ffts` builds
  kernels from them. The hours-long part no longer needs the catalogs or NERSC.
- `survey/nersc_make_survey_integrals.py` makes the rest of what a windowed forecast
  reads from the randoms: the FKP integrals, the density histograms
  and the window matrix. With the table of `survey/make_shot_noise.py`, a machine
  without the catalogs can then run the forecast.
- `bao/thecov_kernels.py cut` writes ShapeFit's kernels (kmax 0.2) from finished BAO
  ones (kmax 0.3), for the bins the two analyses share.
- The windowed covariance and the window matrices take a `data_release`. DR1 reads what
  it always has; another release reads its own kernels, window matrices, survey
  integrals and shot-noise table, each from a folder named after it, and a missing file
  raises.
- ShapeFit's generators accept `--data-release dr2`.
- `tracers.yaml` has DR2's published areas and effective redshifts, and
  `design_budget.yaml` its design budget, with DR1's class floors. The survey tables a DR2
  forecast needs are not shipped (set `DESI_REF_DATA_DIR`).
- `.gitignore` blocks every folder named `dr2`, and a test checks that none is tracked:
  DR2's tables come from catalogs DESI has not released.
- The Lya forecast (`bao/lya.py`, `--space lya`, `make_lya_table.py`) takes a
  `data_release`. The forest noise, footprint and quasar counts are the release's;
  the biases, P_1D and redshift errors are DR1's measurements for every release. The
  table it writes records its `data_release`.
- `survey/make_lya_dr2_tables.py` estimates DR2's Lya survey tables from public data:
  DR1's forests reweighted to DR2's number of observations per quasar, DR2's published
  quasar counts, and the sky its quasars cover. They are not shipped.

### Changed

- `bao/thecov_kernels.py` computes each kernel row in cache-sized blocks of the mesh.
  The kernels are the same to rounding, and the largest bin (QSO) builds about 2.6
  times faster on a 32-core machine.

### Fixed

- The Lya forecast ignored the release level of `DESI_REF_DATA_DIR`: it looked for
  `lya/` directly in that folder instead of in `dr1/`, so setting the variable for the
  other bins broke it.
- `--data-release` reached neither the windowed covariance nor the window matrix, nor
  ShapeFit's nuisance settings, so a forecast for another release would have used DR1's
  survey with nothing raised. A window and a covariance of different releases are now
  refused.

### Labels

Unchanged for DR1, the only release with labels: BAO and ShapeFit regression dumps are
bit-identical to 0.8.1.

## [0.8.1] - 2026-12-29

### Added

- `bao/realization_fits.py`: fits BAO to noisy data at one tracer, cosmology and count, and
  compares the scatter with the Fisher error the labels use. It reports the standard
  deviation and central 68% over Fisher, the share of fits beyond 3 sigma, an outlier
  rate and a plot of the tails. An optional diagnostic for the Fourier frame; see
  `bao/README.md` section 5.

### Labels

Unchanged.

## [0.8.0] - 2026-12-28

### Fixed

- The shot noise in the windowed covariance is now the one DESI's power spectrum
  estimator has (DESI 2024 II Eqs. 10.5-10.6). It reproduces the shot noise DESI
  publishes with its DR1 full-shape spectra to 0.1% on all six bins; before, it was
  1-9% too high. Three things were off: the numerator squared the randoms' weights
  instead of the galaxies', the random term was that of two random files per cap
  instead of DESI's 18, and the normalization painted the 10 Mpc/h cells with
  nearest-grid-point instead of cloud-in-cell. The error depended on density, so
  the change is larger away from DR1's own count.

### Added

- `data/dr1/shot_noise/`: the shot noise per bin against density, built by
  `survey/make_shot_noise.py` from the v1.5 catalogs. `windowed_cov.desi_shot_noise`
  reads it.
- `shapefit/benchmark_desi.py` compares the shot noise with DESI's.

### Labels

Changed: bao `fourier` (sigma and rho, every galaxy and quasar bin) and shapefit
`covar` (all ten targets, every bin). At DR1's counts sigma falls by 0.1-5%; at the
bottom of the N_tracers range by 6% (QSO) to 23% (LRG3_ELG1), and for ELG2 it rises by
up to 6% at the top. Existing `fourier` and `covar` datasets and their emulators need
regenerating. `config`, `lya` and shapefit `mean` are unchanged.

## [0.7.3] - 2026-12-25

### Fixed

- The stored-label test in `tests/shapefit/test_nonpd_fisher.py` checks a row of
  `covar/v1`, all ten targets, through the generator's own task. It compared
  against a label from before 0.7.0's measured-clustering bias, and failed.

### Labels

Unchanged: only a test changed.

## [0.7.2] - 2026-12-24

### Fixed

- ShapeFit comments on the effective redshift: it moves by several percent
  across the N_tracers box on LRG3, not "up to 1.22%", and the spread that
  `validate_forecast.py --check zeff-consistency` requires comes from N_tracers
  alone, not from the cosmology.

### Labels

Unchanged: only comments and docstrings changed.

## [0.7.1] - 2026-12-20

### Changed

- The 20,000-row datasets generated with 0.7.0 are now `v1` of each set they
  belong to: bao `base` and `base_omegak_w_wa` `fourier/v1` and `lya/v1` (each
  with its `_sigma_hrdrag_scaled` copy) and shapefit `base` and `base_w_wa`
  `covar/v1`. Their emulators are deployed under the same names
  (`fourier/v1_sigma_hrdrag_scaled`, `lya/v1_sigma_hrdrag_scaled`,
  `covar/v1`); the omegak `fourier` nets carry no sigma cap, so the
  `_cap100` suffix is gone. Earlier versions of these sets are no longer under
  `data_root()`.
- The `model_config.yaml` usage examples name these data directories, and the
  stored-label test in `tests/bao/test_fourier_eval_windowed.py` reads
  `fourier/v1`.
- The Lya_QSO fiducial table that `bao/make_lya_table.py` writes is rebuilt from
  the current forecast as `models/dr1/base/lya/v1_absolute`; the earlier tables
  are no longer under `data_root()`.

### Labels

Unchanged: this renames datasets and emulators; the labels are 0.7.0's.

## [0.7.0] - 2026-12-15

### Added

- `clustering.galaxy_bias`: the b1 at which a cosmology's galaxy power spectrum
  has the height DR1 measured for the bin, seen in fiducial coordinates and
  averaged over 0.06 < k < 0.20 h/Mpc.
- `data/dr1/clustering_amplitude.csv`, the measured height of every galaxy and
  quasar bin, and `survey/make_clustering_amplitude.py`, which builds it. DESI
  publishes no power spectrum for LRG3_ELG1, so the script measures that one from
  the catalogs.
- `util.available_ntracers`: the tracers of a bin that a complete fiber
  assignment would observe.

### Changed

- BAO and ShapeFit forecasts take b1 from the measured clustering instead of
  matching a halo model to the sampled density. `N_tracers` no longer moves b1:
  it enters through the shot noise, the FKP weights and reconstruction. Before,
  fewer observed tracers meant a higher bias and so a σ that rose too slowly.
- The bias reconstruction uses (`bias_recon`) is the fiducial one and follows b1
  to other cosmologies.
- The halo model sets only the Finger-of-God damping, at the density of the
  survey's targets. `_hod_halo_props` no longer returns a bias.
- The Lyα forest and quasar biases hold the measured power at BAO scales instead
  of b σ8(z).

### Removed

- The per-row `mass_cut_at_floor` of ShapeFit `covar` datasets, its warning, and
  `bao.core.mass_cut_at_floor`: no ShapeFit label uses the halo model.
- `f_interloper` in `tracers.yaml` and `assembly_bias_factor` in `hod.yaml`. The
  measured bias includes both effects.

**Labels:** every BAO quantity (`fourier`, `config`, `lya`) and ShapeFit `covar`
move. At the fiducial cosmology and DR1's counts the galaxy and quasar σ move by
-13% to +10%, and Lyα does not move. Away from DR1's counts and the fiducial the
change is larger: σ rises up to several-fold at low `N_tracers`. Regenerate these
datasets and retrain their emulators. ShapeFit `mean` labels are unchanged.
`eval.py`'s live forecasts no longer match checkpoints trained on earlier labels,
and nothing raises: score those against their own stored test set.

## [0.6.1] - 2026-12-15

### Added

- ShapeFit `covar` datasets save a per-row `mass_cut_at_floor`: 1 where the
  HOD finds no halo mass cut that reaches the sample's tracer density and uses
  the lower edge of its mass grid (10^10 M_sun/h), 0 otherwise. This happens
  only at very low σ8, and the galaxy bias of those rows is too high for the
  sample. `run_fisher` and the build info carry the same flag, and
  `bao.core.mass_cut_at_floor` computes it. Flagged rows are kept as they are,
  and the generator prints a warning with the inputs of each one.
  Finish an interrupted `covar` run with the version that started it: rows in
  an older partial file have no flag, so the resumed dataset cannot be saved.

**Labels:** unchanged. Existing datasets stay valid; they lack the new array.

## [0.6.0] - 2026-12-15

### Changed

- The BAO forecast gives every sampled cosmology the fiducial σ8 (total matter,
  z = 0) and derives A_s, instead of fixing A_s and letting σ8 follow Ω_m, Ω_k,
  w0 and wa. With A_s fixed, σ8 collapses where growth is suppressed (low Ω_m,
  w0 + wa near 0), the halo model cannot reach the tracer's density, and σ
  diverges. ShapeFit's generators, which sample `ln10A_s`, are unaffected.
- The BAO fiducial amplitude is DESI's, ln(10¹⁰A_s) = 3.036394 (σ8 = 0.8076),
  instead of 3.044 (σ8 = 0.8107), and `assert_desi_fiducial` checks it.
  `util.fiducial_sample("shapefit")`, the default cosmology of a ShapeFit
  `forecast`, takes the same value, which ShapeFit's own fiducial already had.

**Labels:** every BAO quantity (`fourier`, `config`, `lya`) moves away from the
fiducial cosmology, up to several-fold at high Ω_m; at the fiducial they move by
less than 0.5%, from the amplitude. Regenerate the BAO datasets and retrain
their emulators. `eval.py`'s live forecasts no longer match BAO checkpoints
trained on earlier labels, and nothing raises: score those against their own
stored test set. ShapeFit labels are unchanged.

## [0.5.0] - 2026-12-12

### Added

- ShapeFit loop-validity k_max. The covar labels' fit range ends where the
  one-loop share of the covariance theory's monopole,
  r = |P0_1loop − P0_tree| / P0_tree, has spent a budget:
  ∫ [(r / `LOOP_TAU`)^`LOOP_POWER` + ε] dk = `LOOP_BUDGET`, with τ = 0.5,
  power 8, budget 0.02 and ε taking half the budget over the full range
  (`core.loop_valid_kmax`, floored at 0.035). A steadily rising r is cut just
  past r = 0.5. Unlike a cut at the first k where r reaches 0.5, the budget
  moves continuously, and at a bounded rate, when r is a bowl whose peak
  passes 0.5. The 4×4 is interpolated between the two whole-bin builds around
  k_max (`fourier_space.loop_valid_cov_phys`), so labels are continuous in the
  cosmology. `core.one_loop_over_tree` measures the ratio (REPT on
  ε·P_lin for the tree level) and restores the theory it evaluated.
- `run_fisher(loop_tau=...)`: `core.LOOP_TAU` by default, `None` for the fixed
  k ≤ 0.2 range. Its output and the covar worker's extras gain `kmax_eff`,
  saved per row in generated datasets.
- `build_prod_likelihood(kmax=...)` builds a shorter fit range, with the
  window resolved on the same grid.
- The build info carries `loop_over_tree`; the ShapeFit
  regression dump records `loop_over_tree` and `kmax_eff`.

### Changed

- The windowed covariance is always built on the k ≤ 0.2 kernel grid and
  sliced to the fit bins, so any fit k_max ≤ 0.2 uses the existing kernels.
- The ShapeFit README no longer says the prior box has no in-domain forecast
  failures, or that REPT adds none over Kaiser. Both held for the unwindowed
  covariance; with the windowed one, REPT's one-loop terms made 11–16% of the
  in-domain uniform box fail. It also lists every module, describes bedcosmo's
  existing eigenvalue floor instead of calling it a follow-up, and drops the
  claim that `bao/core.py` is frozen. AGENTS.md and the README give the Ω_m
  acceptance under the current priors (about 38%).
- A covar sample whose full-range covariance is not positive definite is no
  longer a generator failure when its loop-validity k_max is below the
  failure: it is labeled at that k_max. This fills the high-σ8 hole in the
  uniform prior box (all 144 previously non-PD points tested are labeled, median k_max 0.067).

**Labels:** ShapeFit `covar` changes where the loop-validity k_max falls below
0.2, and nowhere else. On the regression grid 40 of 48 cells are bit-identical,
including every fiducial cell. The 8 high-power cells (BGS highA/highH/highOc,
LRG1 highA/highH/highOc, LRG2 and LRG3 highA, k_max 0.117–0.197) move only in
their 4×4 and targets: by 0.4–12% in σ, except BGS highOc (k_max 0.117), where
σ grows ×1.5–2.5. Among draws from the tempered priors, about 6.4% (base) and
1.1% (base_w_wa) are cut; about a third of the uniform prior box is.
Regenerate the ShapeFit `covar` datasets and retrain their emulators. ShapeFit
`mean` and every BAO label are unchanged.

## [0.4.5] - 2026-12-11

### Added

- `scale_data.py --sigma-cap CAP` (with `--data-release`): caps the `sigma_*`
  labels of rows where the forecast carries almost no information. Per row the
  largest `sigma * sqrt(N_tracers / N_ref)` is brought down to CAP (every
  `sigma_*` target scaled by the same factor, ρ untouched), `N_ref` being the
  tracer's release count. It is applied in physical units before the scale
  expressions and recorded in `scale_info.json` as `sigma_cap`; the output
  directory gains `_cap{CAP}`. `util.load_sigma_cap` reads it back.
- `train.py` records the cap in the checkpoint as `sigma_cap` (value,
  definition, release and this tracer's `n_ref`; `None` when uncapped) and logs
  it as an MLflow param.

### Changed

- `scale_data.py` takes its arguments through argparse; the positional
  `<data_dir> <expr> ...` form is unchanged.

**Labels:** unchanged. `--sigma-cap 100` reproduces the existing
`base_omegak_w_wa fourier/v1_sigma_hrdrag_scaled_cap100` labels to float
precision.

## [0.4.4] - 2026-12-11

### Changed

- The `dr1_base_omegak_w_wa_fourier_fidcoords` entry in `bao/model_config.yaml`
  no longer describes `base_omegak_w_wa fourier/v1` as tempered-prior data: it
  says the architecture search ran on a tempered-prior set, that `fourier/v1` is
  drawn from the prior box alone, and its example selects
  `v1_sigma_hrdrag_scaled_cap100`.

**Labels:** unchanged.

## [0.4.3] - 2026-12-10

### Changed

- Comments and the ShapeFit README no longer name dataset versions that the
  ShapeFit `base` renumbering replaced: `model_config.yaml` cites the searches
  on `base covar/v1` and `base mean/v1` (the uniform-prior-box sets), and the
  unwindowed covariance is no longer said to be what `covar/v1`–`v3` hold.

**Labels:** unchanged.

## [0.4.2] - 2026-12-05

### Added

- `shapefit/generate_mean_data.py` takes `--cosmo-samples`,
  `--cosmo-uniform-fraction`, `--cosmo-uniform-box` and
  `--cosmo-uniform-quantile`, as the covar generator does, so mean and covar
  datasets can be drawn from the same prior chain. The source file is
  recorded in `{tracer}_meta.json` and each row's source in
  `from_cosmo_samples`.

**Labels:** unchanged.

## [0.4.1] - 2026-12-05

### Added

- `shapefit/dr1_likelihood.py`: DESI DR1's compressed ShapeFit-alone
  likelihood (Appendix A, six tracers) with the `mean` labels' theory, the
  same extractor read at DESI's z_eff. One CLASS run serves all six tracers.
  `evaluate` computes the theory on an .npz of cosmologies; bedcosmo's
  tempered DR1 ShapeFit prior fits its surrogate to these files and
  reweights its chains with them.
- `shapefit/generate_covar_data.py` takes `--cosmo-samples`,
  `--cosmo-uniform-fraction`, `--cosmo-uniform-box` and
  `--cosmo-uniform-quantile`, as bao's generator does, through the same
  `bao.core.InputSampler`. The source file is recorded in
  `{tracer}_meta.json` and each row's source in `from_cosmo_samples`.

### Changed

- `InputSampler`'s uniform rows over the prior box (`uniform_box="prior"`)
  take a normal prior's ±`sigma_clip` interval as its box, so ShapeFit's
  Gaussian `omega_b` and `n_s` work in file mode. The `--cosmo-samples`
  options and their sampler are built by `bao.core.add_cosmo_samples_args`
  and `input_sampler_from_args`, shared by both generators.

**Labels:** unchanged.

## [0.4.0] - 2026-12-03

### Removed

- The theta-coordinate label quantities: bao `fourier_thetacoords` and
  ShapeFit `covar_thetacoords`. `forecast`, `get_pipeline`, `train.py`,
  `eval.py` and the plotting CLIs no longer accept them, and a checkpoint
  trained on one no longer has a quantity to be scored against. The Fourier
  labels of both analyses are in DESI's fiducial coordinates only (bao
  `fourier`, ShapeFit `covar`).
- `--coords` from both `generate_covar_data.py` CLIs and from both
  `regress_sigmas.py dump` commands, which now dump the fiducial-coordinates
  arm only.
- The Fourier generator paths that exist only in theta's coordinates:
  `--windowed`/`--no-windowed` and `--nz-slices-path` from the bao generator,
  `--windowed`/`--no-windowed` and `--fixed-template` from the ShapeFit
  generator. bao `--fixed-template` is `--space config` only, and
  `--space fourier --tracer-bin Lya_QSO` is refused (use `--space lya`).
  The library functions (`run_fisher`, `fixed_template_fisher`) still compute
  these forecasts.
- `desi_reference._prod_fourier_targets` and `_label_task` take no `coords`;
  ShapeFit's `_prod_covar_targets` and `_label_task` take neither `coords` nor
  `windowed`.

### Changed

- `run_fisher` in both analyses defaults `coords` to the windowing: DESI's
  fiducial coordinates on the windowed path (its default), theta's on the
  unwindowed and sliced-n(z) paths. It used to default to theta's on every
  path, so a default call was not the labels' cell. Diagnostics that call it
  without `coords` (`bao/axis_scan.py`, `shapefit/validate_forecast.py`,
  `shapefit/plot_ntracers_dependence.py`) now forecast in fiducial
  coordinates; they agree with before at the fiducial cosmology and differ
  away from it.
- `plotting/compare_emulators.py`, `plotting/compare_data.py` and
  `bao/axis_scan.py` default to `fourier` datasets.

**Labels:** unchanged. The `fourier` and `covar` labels are computed as
before; the regression harness matches main bit for bit on every array both
dumps share. Existing `fourier_thetacoords` data and models stay on disk but
nothing reads them.

## [0.3.7] - 2026-12-02

### Added

- `plotting/visualize_training_data.py --sample-source` writes
  `{tracer}_sample_source.png`. It plots each target against `Om`, with points
  colored by where the row's cosmology came from (the cosmology-sample file or
  the uniform draw over the prior box, as recorded in `from_cosmo_samples`),
  plus one panel per other cosmology input colored by that input. A split
  without `from_cosmo_samples` is skipped, with a message.

### Fixed

- `scale_data.py` copies every other array in each `.npz` (such as
  `from_cosmo_samples`) into the scaled copy unchanged. It used to keep only
  `x`, `y`, `param_names` and `target_names`, so scaled datasets lost the
  record.

**Labels:** unchanged.

## [0.3.6] - 2026-12-02

### Added

- `train.py` trains on datasets whose rows do not all carry every target. A
  `target_mask` array (bool, shaped like `y`) in both the train and test
  `.npz` marks the entries each row carries. Masked entries are left out of
  the loss, the target standardization, the output clamp range, the
  selection metrics and the per-target summaries. The `cov` metric scores
  each set of rows that carries the same targets on its own covariance. Rows
  are dropped only when a carried target is non-finite. Datasets without a
  mask train exactly as before.

**Labels:** unchanged.

## [0.3.5] - 2026-12-02

### Added

- `eval.py --compare RUN_ID RUN_ID [...]` overlays two to four trained runs
  on one set of `eval_vs_<input>_*.png` figures, all scored on the first run's
  test split (`--tracer-bin` picks the tracer's split, `--data-dir` overrides
  the dataset). `--labels` names them in the legend. The runs must predict the
  same quantity from the same inputs, or it raises. Figures go to
  `plots/<analysis>_eval_compare_<tracer>/` unless `--save-path` is given.
  `eval.compare_runs` is the same thing from Python.

### Changed

- In the per-input figures, each model's median and p90 lines are a darker
  shade of its dot color (blue dots, navy lines for a single model, in place
  of red lines), the true row is gray, and the legend sits above the panels.

**Labels:** unchanged.

## [0.3.4] - 2026-12-01

### Added

- `eval.py` writes one `eval_vs_<input>_<timestamp>.png` per network input
  (plus one against `Om`, labeled as derived, when the inputs are `omega_cdm`,
  `omega_b`, `h`). Each
  shows every target's true value, prediction, |error| and |error|/|true|
  against that input, with the binned median and 90th percentile on the
  error rows. The title names the release, analysis, cosmo model, quantity,
  data version and tracer, and the network's shape and selected epoch. Both
  analyses get them, from training's automatic eval and from `eval.py` alike.

**Labels:** unchanged.

## [0.3.3] - 2026-12-01

### Fixed

- `util.transform_emulator_targets_inverse` decodes tensors out of place, so
  gradients flow through `predict` and the emulator likelihood: the in-place
  column writes raised "modified by an inplace operation" under autograd.
  Values are unchanged.

**Labels:** unchanged.

## [0.3.2] - 2026-12-01

### Changed

- ShapeFit `model_config.yaml`: new network shapes from a config search on the
  design-N-box datasets. `default` (base covar) is a 96-wide, 13-block ResNet
  (was 32-wide) and `mean` (base mean) 128-wide with 8 blocks (was 64-wide with
  4). A retrain with `--nn-model default` or `mean` now builds the larger nets.
  Existing checkpoints are unaffected: each stores its own shape.

### Added

- ShapeFit `base_w_wa_covar` (64-wide, 13 blocks) and `base_w_wa_mean`
  (96-wide, 6 blocks) blocks; select them with `--nn-model`.

**Labels:** unchanged.

## [0.3.1] - 2026-11-28

### Changed

- `train.py` selects the checkpoint of networks without `sigma_` targets (the
  ShapeFit `mean` emulators) on the new `value` metric instead of the raw test
  MSE: the mean over targets of the median |pred − true|, divided by each
  target's interquartile range in the training labels. `--select-metric`'s
  `sigma` (and so the default `cov`) falls back to `value` instead of
  `test_loss`, and `selected_on` records it. Mean checkpoints trained before
  this, the base mean v4 emulators included, were selected on test MSE;
  `--select-metric test_loss` still selects that way.

### Added

- `--select-metric value`; the `epoch_value_score` and `value_score` MLflow
  metrics and `value_loss.png` for networks without `sigma_` targets.

**Labels:** unchanged.

## [0.3.0] - 2026-11-24

### Changed

- ShapeFit covariance labels are forecast in DESI's fiducial coordinates by
  default, as bao's Fourier labels are. The template stays at θ; θ's field
  is seen through the AP dilation q' = D_θ/D_fid at z_eff, where the frozen
  thecov kernels and the window are exact. `generate_covar_data.py` takes
  `--coords {fiducial,theta}`: fiducial coordinates write to `covar/`,
  θ coordinates to the new quantity `covar_thetacoords/`. `--no-windowed` and
  `--fixed-template` resolve to `theta`; an explicit `--coords fiducial` there
  is refused.
- ShapeFit σ and ρ are now those of the quantities the `mean` labels are in
  (DESI's compressed parameters of θ against the DESI fiducial), so they
  mean what bao's σ(D/r_d) mean. Before, they were the template's own
  parameters: σ(qiso) and σ(qap) fractional rather than errors on the mean's
  r_d-normalized q, σ(f_sigmar) relative to the template's f σ_r(8) rather
  than DESI's f σ_r(8 r_d,θ/r_d,fid), and σ(m) at the template's pivot
  rather than DESI's. The factors are 1 at the fiducial and can be far from
  it elsewhere; bedcosmo's likelihood assumed this convention all along.
- `util.check_checkpoint_coords` covers ShapeFit: eval refuses a `covar`
  checkpoint without a matching `coords` record, as it does for bao `fourier`.
  `train.py` records `coords` for ShapeFit quantities. The check now also runs
  when `--quantity` is passed explicitly and equals the checkpoint's recorded
  quantity (bao too); an explicit different quantity is still scored as asked.
- `shapefit/frozen_kernel_check.py` has a `fidcoords` arm (fiducial
  coordinates, frozen kernels) beside the theta-coordinate ones.
- `shapefit/regress_sigmas.py` dumps both arms (`covar/`, `covar_thetacoords/`)
  with the template-basis 4×4 and the map to the mean's quantities.

### Added

- `util.COORDS_QUANTITY` and `util.quantity_coords` (bao's
  `FOURIER_QUANTITY` and `fourier_coords` remain);
  `shapefit.core.COORDS`, `fiducial_dilation`, `mean_convention`;
  `shapefit.fourier_space.to_mean_basis`; `coords` on
  `build_shapefit_likelihood`, `build_prod_likelihood` and `run_fisher`
  (library default `theta`); `f_sigmar_ref` in `run_fisher`'s output.
- `forecast("shapefit", ..., quantity="covar_thetacoords")`.
- `shapefit/fid_frame_check.py`, the ShapeFit counterpart of
  `bao/fid_frame_check.py`: `covar` and `covar_thetacoords` scored against
  references with kernels and window rebuilt at θ, at Ω_m points and at
  bao's w0/wa points, for all six tracers, and the figure
  (`plots/shapefit_fid_coords_validation.png`).

**Labels:** ShapeFit `covar` moves: fiducial coordinates, and σ/ρ in the
mean labels' quantities (both coordinate systems). Every ShapeFit covar
dataset and emulator needs regenerating; existing `covar/v*` are θ-coordinate,
template-convention sets, and eval refuses their checkpoints under `covar`.
bao and ShapeFit `mean` unchanged.

## [0.2.0] - 2026-11-24

### Changed

- The data and run-output tree moved from `$SCRATCH/bedcosmo/num_tracers/emulator/`
  to `$SCRATCH/tracer-forecast-emulator/`, with the same layout below it
  (`{bao,shapefit}/{training_data,models,mlruns,logs,...}`).
  `scripts/move_data_root.sh --apply` moves an existing tree and rewrites the
  absolute artifact paths in its `mlruns/**/meta.yaml` (a dry run without the flag). Checkpoints that record the old `data_path` still find their
  test split: eval rebuilds the path from the checkpoint's release, cosmology
  model, quantity and version.
- `util.get_default_save_path` no longer raises when `SCRATCH` is unset; it uses
  the same `~/scratch` fallback as every other path.

### Added

- `util.data_root(analysis=None)`, the one place that root is defined.
  `TFE_DATA_ROOT` overrides it; the submit scripts honor it too.

**Labels:** unchanged.

## [0.1.2] - 2026-11-23

### Removed

- The per-analysis lab notebooks `bao/CHANGELOG.md` and
  `shapefit/CHANGELOG.md`. They remain in git history (last present at 0.1.1).
  Code comments, docstrings, help text, printed messages and READMEs no longer
  cite their sections; comments that narrated history now state what the code
  does and why.
- `bao/HOD.md`. The bias model it described is documented where it is
  implemented: `bao/core._hod_halo_props` and the Tinker helpers' docstrings,
  `hod.yaml` (parameters and their literature anchors) and a "Galaxy bias"
  entry in `bao/README.md`. Its assembly-bias table and its claim that f_sat
  feeds Σ_⊥ no longer matched the code.

### Changed

- The error `util.check_checkpoint_coords` raises for a checkpoint without
  `coords` no longer names a notebook section.
- `hod.yaml`'s header states the satellite occupation the code uses (a soft
  erf gate, not a hard step).

**Labels:** unchanged.

## [0.1.1] - 2026-11-23

### Added

- `forecast(analysis, tracer, N_tracers, *, quantity=None, **cosmology)`
  computes one forecast as `{target_name: float}`. It covers bao `fourier`
  (default), `fourier_thetacoords`, `config` and `lya`, and ShapeFit `covar`.
  It runs the training-data generator's own worker and task, so a forecast
  equals the label the generator would write.
- `predict(ckpt, inputs)` takes a checkpoint (path or loaded dict) and returns
  physical emulator outputs. It applies the full decode: `log_inputs`,
  standardization, `log_normalize`, `scale_expressions`. Inputs outside the
  training box raise `EmulatorExtrapolationWarning`.
- `emulator_box(ckpt)` returns a checkpoint's training box per input.
- All of the above are importable from the package root without importing
  torch, jax or desilike.

### Changed

- `eval.py` scores against `forecast` for the quantities `forecast` covers.
  For bao `covar` and ShapeFit `mean` it still scores against
  `util.get_pipeline`'s ground truth.
- `eval.py` and `plotting/check_nz_scaling.py` decode predictions through
  `predict`. The outputs are bit-identical to before.
- The bao data-generation drivers default to `--cosmo-model base`. They
  defaulted to `base_w_wa` (`generate_training_data.sh`) and
  `base_omegak_w_wa` (`submit_generate_training_data.sh`).
- The root `README.md` is now a task-ordered user's guide.

**Labels:** unchanged.

## [0.1.0]

Everything before this file existed. See `git log`; the per-analysis lab
notebooks (`bao/CHANGELOG.md`, `shapefit/CHANGELOG.md`) are in its history.
