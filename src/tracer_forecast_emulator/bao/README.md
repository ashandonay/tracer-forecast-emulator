# BAO forecast pipeline

Forecasts DESI BAO distance errors — `σ(D_H/r_d)`, `σ(D_M/r_d)`, `σ(D_V/r_d)` —
as a function of cosmology and tracer count, in **two independent covariance
frames** (Fourier-space and configuration-space), and generates training data
for an emulator that maps

```
(cosmology θ, N_tracers)  ──►  [ σ(D_H/r_d), σ(D_M/r_d), σ(D_V/r_d) ]
```

The same σ-triplet is produced by both frames, so they are directly comparable.

---

## Module layout

```
core.py                  shared base: BAO likelihood + cosmology + sampling engine
├─ fourier_space.py      Fourier-space Fisher backend  (P(k) analytic Gaussian cov)
├─ config_space.py       config-space backend          (ξ(s) Grieb Gaussian cov) + MCMC engine
fkp_analytic_cov.py      FKP / Grieb cov building blocks (used by config_space)

lya.py                   the Lya forest's own Fisher (auto + cross, the release's noise, P_1D,
                         HCDs, continuum projection); Lya_QSO does not go through core
make_lya_table.py        Lya_QSO table at the fiducial (absolute or ratio_to_nominal)
lya_sky_check.py         Lya diagnostics: sky coverage, continuum cut, exact projection

generate_covar_data.py   unified Fisher training-data runner   (--space fourier|config|lya)
generate_training_data.sh   all-tracer driver -> shared auto-versioned folder
mcmc.py                 unified BAO MCMC                      (--space fourier|config)

windowed_cov.py          thecov survey-kernel covariance (the --windowed default)
thecov_kernels.py        build / cache the per-tracer thecov kernels

desi_reference.py        DESI reference σ (bao-recon) + --regen-syst — frame-agnostic
desi_syst.py             DESI_SYST_INFLATION table + apply_desi_syst
comparison_plots.py      comparison plots: [forecast|cov|theory] (default forecast)
realization_fits.py      diagnostic: BAO fits to noisy data vs the Fisher error (§5)

plot_nz_cov_scaling.py   diagnostic: emulator inputs/outputs vs N_tracers, fiducial cosmo
```

Diagnostics and one-off validators not listed above — `audit_kernels.py`,
`axis_scan.py`, `dump_fiducial_cov.py`,
`fid_frame_check.py`, `frozen_kernel_check.py`, `plot_frozen_kernel.py`,
`kernel_interp_test.py`, `nsweep_sigma_impact.py`,
`regress_report.py`, `validate_thecov_lrg2.py`,
`validate_thecov_survey_lrg2.py`,
`window_factor_per_tracer.py` — are each documented by their own module
docstring.

The N_tracers box itself is `ntracers_range` in the package-root `util.py`: the
range of N each bin takes over the release's design budget, read from
package-root `design_budget.yaml` and the vendored DESI tables.

### Dependency direction (acyclic)

```
              core.py
        (build_bao_likelihood, _to_bao_cosmo_params,
         priors/constraints, generate_dataset engine,
         SIGMA_TARGET_NAMES, _ISO_TRACERS)
                │                │
        ┌───────┘                └───────┐
        ▼                                ▼
  fourier_space.py                 config_space.py
        │         │                ┌──────┘     │
        ▼         └────────┐       ▼            ▼
        └──────► mcmc.py ◄─────┘   (XiSigmaGenerator)
       (--space fourier|config)
                  generate_covar_data.py  (imports all three)
```

`core` imports neither backend; the two backends are independent siblings; the
runners sit on top. `core` is a library (no CLI).

---

## The two covariance frames

| | **Fourier** (`fourier_space.py`) | **config** (`config_space.py`) |
|---|---|---|
| Observable | P(k) multipoles | ξ(s) multipoles |
| Covariance | thecov survey-kernel Gaussian, windowed | first-principles Grieb 2016 Gaussian ξ-cov, windowed by the bundle's W |
| Fisher | desilike likelihood → q-Fisher → σ | native-ξ Jacobian + Schur-marg → σ |
| Cosmology-varying cov | yes | yes |
| DESI-data dependence | none | none (bundle window/grid only as a fixed frame) |

**Sparse tracers (BGS, QSO; `core._ISO_TRACERS`)** are fit isotropically
(`qiso`, monopole only) in *both* frames, matching DESI Adame+24. `σ(D_V/r_d)`
is the constrained quantity; `σ(D_H/r_d)` and `σ(D_M/r_d)` are the degenerate
projections of the single `qiso` dilation. All other tracers use the anisotropic
`qpar/qper` fit.

The two frames carry the same target contract but do **not** give the same
numbers: at the fiducial cosmology and DR1 `N_tracers` the windowed Fourier σ
and the config σ differ by tens of percent, by tracer and distance. They are two different forecasts, not a cross-check of one. Measure the
gap rather than quoting it:

```bash
python comparison_plots.py score --space frames
```

---

## Environment

All scripts run from `bao/` with the emulator conda env:

```bash
cd ~/tracer-forecast-emulator/src/tracer_forecast_emulator/bao
LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \
  ~/miniconda3/envs/emulator/bin/python <script.py> [args]
```

`SCRATCH` must be set for the default training-data save path.

**Pinned dependencies.** desilike @ `4cfd6bec`, cosmoprimo @ `1b100803`,
`lsstypes`.

> **Install from these SHAs, never bare `main`.** Neither package is on PyPI and
> both report `Version: 1.0.0` permanently, so `pip show` cannot tell two
> installs apart — check `direct_url.json` in the `.dist-info` instead. A bare
> `git+https://...` install silently takes whatever `main` is that day.
>
> ```bash
> pip install --no-deps --force-reinstall \
>   "desilike @ git+https://github.com/cosmodesi/desilike@4cfd6bec" \
>   "cosmoprimo @ git+https://github.com/cosmodesi/cosmoprimo@1b1008033a6e92b95ac24146772417cd86c9c68f"
> pip install "lsstypes @ git+https://github.com/adematti/lsstypes"
> ```

`regress_sigmas.py` checks that a dependency change leaves the σ-triplets
untouched — run `dump` before and after, then `compare`.
`mcmc.py` additionally needs `blackjax`, and its chains are *not* expected to
reproduce across a desilike upgrade (samplers were rewritten upstream). NERSC's
`~/.conda/envs/emulator` is still on the old versions; match the pins before
generating training data there.

---

## 1. Emulator training data (Fisher)

`generate_covar_data.py` is the per-tracer entry point. It draws constrained
Latin-hypercube samples of `(N_tracers, cosmology)`, runs the chosen frame's
Fisher per sample in a spawn `Pool`, and writes versioned `train`/`test` `.npz`.
**`generate_training_data.sh` is the all-tracer driver** — it runs every tracer
into one shared, auto-incremented version folder (no overwrite):

```bash
# all 6 tracers -> next free v{N} (DR1, config space, base model)
bao/generate_training_data.sh --space config --cosmo-model base --n-samples 10000

# DR2 counts — same factors, different anchor (lands in its own v{N}).
# Fourier only: config space reads DESI's DR1 correlation bundles and raises for dr2.
bao/generate_training_data.sh --space fourier --data-release dr2 --cosmo-model base --n-samples 10000

# single tracer, by hand (auto-versions per save() call — prefer the driver)
python generate_covar_data.py --space config --data-release dr1 --tracer-bin LRG2 \
    --cosmo-model base --n-samples 5000 --workers 16

# Lya_QSO: its own forecast (bao/lya.py), written under the `lya` quantity
python generate_covar_data.py --space lya --tracer-bin Lya_QSO --cosmo-model base \
    --n-samples 20000 --workers 24 --ntracers-dist loguniform
```

- Lya_QSO takes its forest noise, footprint and quasar counts from the release and its
  biases, P_1D and redshift errors from DR1. DR2's survey tables are not shipped:
  `survey/make_lya_dr2_tables.py` estimates them from public data.
- Output: `$SCRATCH/tracer-forecast-emulator/bao/training_data/{data_release}/{cosmo_model}/{quantity}/v{N}/{tracer}_{train,test}.npz`,
  where `{quantity}` is `config`, `lya` or, for `--space fourier`, `fourier`,
  with `target_names = [sigma_DH_over_rd, sigma_DM_over_rd, sigma_DV_over_rd]`
  and the cosmo + `N_tracers` inputs in `x`.
- `--data-release` ∈ {`dr1`, `dr2`} picks the DESI release whose design budget sets
  the `N_tracers` box (`util.ntracers_range`, drawn log-uniform by default) and forms
  the `{data_release}` path segment. Train with the matching `train.py --data-release`.
- `--cosmo-model` ∈ {`base`, `base_w`, `base_w_wa`, `base_omegak`, `base_omegak_w_wa`}
  selects which cosmology parameters vary.
- **`--space config` ignores `--area`/`--zrange`** — its
  survey frame (window + footprint) is fixed by the DESI DR1 bundle. Those flags
  only affect `--space fourier`.
- **z_eff is derived per sample in both spaces** from the n(z) slices at the
  sample's `N_tracers`, with DESI 2024 III Eq. (2.1) evaluated in DESI's
  fiducial frame (`util.effective_redshift`). It moves
  with `N_tracers` and not with cosmology. `--z-eff` pins it, in either space.
  The `tracers.yaml` value is DESI's published reference, not an input.
- **`--space fourier` labels are the windowed forecast in DESI's fiducial
  coordinates**, and nothing else. The covariance is built from the cached
  thecov survey kernels (`windowed_cov.py`) with the matching window matrix on
  the theory; it needs a BAO-grid kernel per tracer at `--kmax-cov 0.30` and
  costs ~9 s and 3.3–6.5 GB per sample per worker. The frozen kernels and the
  window are survey geometry built at the fiducial, so they are exact in
  DESI's coordinates, and θ enters through the AP dilation q' = D_θ/D_fid: the
  labels stay consistent away from the fiducial, w0/wa/Ω_k included. They are
  written to `fourier/` (`core.FOURIER_QUANTITY`), and train/eval select them
  with `--quantity fourier`. The forecasts that exist only in θ's own
  coordinates (unwindowed, sliced n(z), the fixed-template fit) are not label
  options; `--fixed-template` is `--space config` only.

- **Generation is resumable**. Finished rows go to
  `{save_path}/{tracer}_partial.npz`, beside the `v{N}` directories, every
  `--checkpoint-every` samples (default 200), at the end of each round and on
  exit; it is removed once the splits are saved. After a kill, rerun the same
  command with `--resume`: only the missing rows are generated, and the dataset
  is the one an uninterrupted run would have written, row order and train/test
  split included. A resume is refused unless every argument but `--workers`
  and `--maxtasksperchild` matches the interrupted run; without `--resume`, an
  existing partial file is an error. Through the driver, pin the version the
  killed run printed, so tracers that already finished are skipped:

  ```bash
  bao/generate_training_data.sh <same flags> --version N -- --resume
  ```

  Rows come back in draw order (round by round, each round in
  `InputSampler.draw`'s order), not in the order the pool finished them.
  `shapefit/generate_covar_data.py` shares the mechanism.

### Legacy Fourier covariance-triplet CLI

`fourier_space.py` has its own `main()` that emits the older **2×2 covariance**
target (`cov_DH_DH, cov_DH_DM, cov_DM_DM`) instead of the σ-triplet — used only
if you specifically need that contract:

```bash
python fourier_space.py --tracer-bin LRG2 --cosmo-model base --n-samples 5000
```

---

## 2. MCMC sampling

One CLI (`mcmc.py`), pick the frame with `--space`; both reduce the posterior
to the same σ-triplet.

```bash
# one CLI, pick the frame with --space {config|fourier}

# Fourier — sample the desilike likelihood object
python mcmc.py --space fourier --tracers LRG2 QSO --cov analytic --data-release dr1
python mcmc.py --space fourier --cov bundle              # DR1 RascalC cov_ξ as precision
python mcmc.py --space fourier --cov bundle --seeds 42 43 44 45 46   # sweep → error bars

# config — native-ξ theory + Grieb/bundle cov (config_space section 4)
python mcmc.py --space config                           # all tracers → mcmc_config.json
python mcmc.py --space config --tracers LRG1 --seeds 42 43 44 45 46  # merge-updates LRG1 only
```

- `mcmc.py --space {config|fourier}` is the single MCMC CLI.
  - `--space fourier --cov {analytic|bundle|both}`: `analytic` = pipeline Gaussian
    cov; `bundle` = DESI DR1 cov_ξ substituted via `precision = Mᵀ cov_ξ⁻¹ M`,
    `M = W·H_Hankel`. `--apmode auto` → `qiso` for BGS/QSO. `nwalkers` default 64
    (needs `≥ 2·ndim`). `--save-chain` dumps to `chains_fourier/` (debug).
  - `--space config --cov {gaussxi|bundle|both}`: native-ξ theory + Grieb/bundle
    cov via raw emcee on `config_space.make_log_prob`. `nwalkers` default 48.
- Each space writes one combined seed-sweep file — `mcmc_config.json` /
  `mcmc_fourier.json`, schema `{tracer: {cov: {seed: {DH,DM,DV}}}}`. Each run
  **merge-updates** only the (tracer, cov) it ran over `--seeds`, leaving the rest
  intact; `comparison_plots.py forecast` reads the sweep for both the scatter
  points (mean over seeds) and the σ-of-σ error bars.

Reference σ for both is **DESI bao-recon stat-only** (not `desi_data.csv`, whose
published σ folds in the systematic budget); see `desi_reference.py`.

## 3. Comparison plots (`comparison_plots.py`)

One script, three plots, selected by a positional subcommand (default `forecast`):

```bash
# forecast σ: Fisher + MCMC vs DESI bao-recon (default; bare run == forecast config)
python comparison_plots.py                       # → bao_forecast_comparison_config_dr1.png
python comparison_plots.py forecast --space fourier   # windowed, as the labels are

# ξ-covariance: Grieb Gaussian vs DESI bundle RascalC, 3×6 grid
python comparison_plots.py cov --matrix both     # → cov_comparison_{corr,cov}_dr1.png

# theory ξ: pipeline native ξ(s) vs bundle data
python comparison_plots.py theory                # → theory_comparison_dr1.png
```

- `comparison_plots.py [forecast] --space {config|fourier}` — σ(DH/DM/DV) and ρ
  comparing, per tracer, Fisher and MCMC in both the analytic and bundle covariance
  against DESI bao-recon. Fisher live; MCMC from the combined seed-sweep json
  (`mcmc_config.json` / `mcmc_fourier[_windowed].json`) — mean ± σ-of-σ over seeds.
  Marker **color = cov** (analytic/bundle), **shape = estimator** (○ Fisher, ◇ MCMC).
  → `bao_forecast_comparison_{space}_dr1[_windowed|_unwindowed].png`.

  **The analytic Fisher series is the closure test.** It runs the label
  generators themselves at DR1's N — `desi_reference._prod_config_targets` /
  `_prod_fourier_targets`, which build `generate_covar_data`'s own task and call
  the worker body (`config_space.xi_sigma_task`, `fourier_space.fisher_sigma_task`)
  — so z_eff is derived per sample and Fourier is windowed at kmax 0.30, in
  DESI's fiducial coordinates, exactly as in the labels. `tests/bao/test_closure_matches_labels.py` holds it
  bit-for-bit. `--no-windowed` draws the unwindowed Fourier forecast instead, as
  a diagnostic.

  **The DESI-covariance series are diagnostics, not closure**: the config
  `bundle` arm (DESI's RascalC ξ-cov), `--m-projected` and `--desi-kcov`
  substitute DESI's own covariance on purpose. The MCMC markers come from
  `mcmc.py` sweeps, which derive z_eff at DR1's N like the Fisher series.
- `comparison_plots.py cov --matrix {corr|cov|both}` — 3×6 grid of analytic Grieb
  Gaussian vs DESI bundle RascalC covariance and their difference. →
  `cov_comparison_{matrix}_dr1.png`.
- `comparison_plots.py theory` — 2×3 grid of s²·ξ_ℓ: bundle data vs pipeline native
  ξ-theory (BB=0) vs theory + best-fit broadband. → `theory_comparison_dr1.png`.

The Fourier-frame **bundle** Fisher substitutes the DESI bundle ξ-cov as a Fourier
precision (`Mᵀ cov_ξ⁻¹ M`); the config frame's native-ξ bundle Fisher is the
faithful one (the Fourier M-projection loses information and overshoots).

---

## 4. DESI systematic-error layer (post-emulator)

The emulator predicts **statistical** σ (matched to `bao-recon stat-only`). DESI's
published total adds a small, mock-calibrated systematic budget in quadrature,
`σ_tot² = σ_stat² + σ_sys²`. That budget is *not* first-principles and cannot be
emulated across cosmology/N_tracers, so it is applied as a fixed, opt-in scaling
**after** the emulator — the training data stays clean σ_stat.

```python
from desi_syst import apply_desi_syst, DESI_SYST_INFLATION
sigma_tot = apply_desi_syst(sigma_stat_triplet, "LRG2")   # array (...,3) or dict
```

- `DESI_SYST_INFLATION[tracer][q] = σ(bao-recon_syst)/σ(bao-recon_stat-only)` — DESI's
  *measured* per-tracer, per-distance inflation (not a tuned coefficient). Range
  ~1.00–1.07; BGS/QSO ≈ +0.6–0.7 %, largest are LRG3+ELG1 q∥ and ELG2 q⊥ (~+6 %).
- Diagonal scaling on `[DH, DM, DV]` (SIGMA_TARGET_NAMES order); iso tracers (BGS, QSO)
  carry the single qiso factor on all three. Fixed at the DESI fiducial / DR1 n̄ — the
  one assumption is that `σ_sys/σ_stat` is roughly cosmology- and n̄-independent (a
  second-order error since the budget is ≤7 %).
- Regenerate / verify the table from the `_syst` .h5 files (must be downloaded):
  `python desi_reference.py --regen-syst` (flags any drift vs the frozen table).
  The table and `apply_desi_syst` live in `desi_syst.py`; the regeneration CLI
  is on `desi_reference.py`, which reads the `_syst` .h5 files.

---

## 5. Is the Fisher error the scatter of real fits? (`realization_fits.py`)

A Fisher error assumes that the best fit responds linearly to the noise. Where the
BAO feature is weak, a noise fluctuation can be mistaken for it and the fit lands far
from the truth. This optional check measures that at one tracer, cosmology and count:
it draws noisy spectra from the label's own Fourier likelihood, fits each, and
compares the scatter with the label's Fisher error. It does not change the labels.

```bash
# 1,000 fits at DR1's count and the fiducial cosmology
python realization_fits.py run ELG2 --K 1000 --nproc 16

# another cosmology and count
python realization_fits.py run ELG2 --Om 0.45 --N-tracers 1.4e6 --K 1000 --nproc 16

# table of saved runs, and one tail plot for up to three of them
python realization_fits.py report A.npz B.npz C.npz
```

The table gives, per dilation, the standard deviation and the central-68% half width of
the fits over the Fisher error, the bias, the share of fits beyond 3 Fisher errors, and
the share on the edge of the fit range. The **outlier rate** is the weight of a flat
component beside the Fisher Gaussian. The plot shows the share of fits further off than
x Fisher errors, with the band that the same number of Gaussian fits would fall in.

- **The fit range is ±20% around the truth**, DESI's width. Once the Fisher error nears
  10%, that range sets the scatter, and neither the ratio nor the outlier rate measures
  the data. The outlier rate is already uncertain by a few percent at 8%.
- **Runs share their noise.** `--seed` selects a block of noise realizations, and the
  same block is used at every cosmology and count of a tracer. Differences between runs
  are therefore precise, but the runs are not independent tests. Change `--seed` for
  independent noise.
- **The noise is Gaussian**, with the covariance at the sampled cosmology.
  `--fit-cov fiducial` fits with the fiducial-cosmology covariance, as DESI does.
- Lya_QSO has its own forecast and is not covered.

Output goes to `realization_fits/` under `util.data_root("bao")`, named by the point and
the commit; an existing file is never overwritten. A worker peaks near 8 GB. On
16 workers, 1,000 fits of an anisotropic bin take roughly 15 minutes; BGS and QSO
(isotropic) are several times faster.

---

## Conventions

- **Fiducial cosmology:** `Ω_m = 0.3152`, `h·r_drag = 99.08` (`core.PARAM_DEFAULTS`
  + the frame `_FID`). `h` is fixed; `r_drag` enters via `r_d = h·r_drag / h_fid`.
- **Amplitude:** every sampled cosmology has the fiducial σ8 (total matter,
  z = 0), and A_s is derived (`core._to_bao_cosmo_params`). BAO constrains
  neither; σ8 is the one held because the BAO damping depends on late-time matter
  clustering. The height of the galaxy power spectrum is fixed separately (below). ShapeFit samples `ln10A_s` instead.
- **σ(D_V/r_d)** from the Fourier 2×2 cov uses the AP combination
  `D_V/r_d = (z · (D_M/r_d)² · (D_H/r_d))^(1/3)`
  (`fourier_space._cov_to_sigma_triplet`); the config frame produces it natively.
- **Broadband follows DESI 2024 III per frame**. Fourier: `pcs`
  splines, 9 per fitted multipole. Config: DESI's `pcs2` — the b_{ℓ,0}, b_{ℓ,2}
  polynomial columns of `bb_basis` plus the Hankel-transformed a_{2,0}, a_{2,1}
  spline columns of `pcs2_spline_columns` on the quadrupole; the native ξ theory
  itself is evaluated with its broadband zeroed.
- **Fit conventions (both frames, DESI 2024 III Table 5):** Σ⊥ ~ N(fid, 1),
  Σ∥ ~ N(fid, 2), σ_s ~ N(fid, 2), centred on our physics fiducials; `dbeta` fixed
  in monopole-only (qiso) fits. Config derivatives are 5-point finite differences;
  Fourier's desilike Fisher is exact.
- **Galaxy bias holds the measured clustering fixed.** The signal and the cosmic
  variance depend on the height of the galaxy power spectrum, which is observed.
  `clustering.galaxy_bias` returns the b1 that gives the sampled matter field the
  height DR1 measured for the bin (`data/dr1/clustering_amplitude.csv`, built by
  `survey/make_clustering_amplitude.py`), in fiducial coordinates and averaged
  over the BAO scales. It depends on the cosmology and not on `N_tracers`, which
  counts the fibers spent on a fixed set of targets: N enters the shot noise, the
  FKP weights and reconstruction. The Lyα forest's b_F and the quasars' b_Q are
  held the same way. DESI's BAO errors are not an input.
- **The halo model sets only the Finger-of-God damping**: the velocity dispersion
  of the satellites of a central/satellite HOD on a Tinker+08 mass function
  (`core._hod_halo_props`, shapes from the literature in `hod.yaml`). Its mass cut
  is solved at the density of the survey's targets, `util.available_ntracers`.

---

## Key API (in `core.py` unless noted)

| symbol | role |
|---|---|
| `build_bao_likelihood(..., lean=, apmode=)` | core model build; `lean=True` returns just template + nuisances (config path) |
| `generate_dataset(..., worker_fn, make_task)` | backend-agnostic sampling + parallel engine (requires `worker_fn`) |
| `SIGMA_TARGET_NAMES` | unified emulator target `[sigma_DH_over_rd, sigma_DM_over_rd, sigma_DV_over_rd]` |
| `_ISO_TRACERS` | `("BGS", "QSO")` — isotropic (qiso) tracers |
| `fourier_space.run_fisher` / `_worker_run_fisher_sigma` | Fourier Fisher + σ-triplet worker |
| `config_space.XiSigmaGenerator` | per-tracer config σ-triplet generator (varies cosmology + N_tracers) |
| `config_space.build_native_theory_mcmc` / `make_log_prob` | config-space MCMC engine; emcee driver `_run_emcee` is in `mcmc.py` |
