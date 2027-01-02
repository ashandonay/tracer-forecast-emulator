# ShapeFit (full-shape) forecast pipeline

Forecasts DESI full-shape errors on the ShapeFit compressed parameters —
`σ(qiso)`, `σ(qap)`, `σ(f_sigmar)`, `σ(m)` plus their 6 pairwise correlations —
as a function of cosmology and tracer count, and generates training data for
two per-tracer emulators consumed by bedcosmo's `num_tracers` experiment:

```
covar : (cosmology θ, N_tracers) ──► [σ(qiso), σ(qap), σ(f_sigmar), σ(m), ρ×6]
mean  : (cosmology θ)            ──► [qiso, qap, f_sigmar, m]
```

The σ and ρ are those of the quantities the mean labels are in — DESI's
compressed parameters of θ against the DESI fiducial — as bao's are σ of the
D/r_d its means predict. `covar` forecasts them in DESI's fiducial coordinates.
See "Coordinates and the label convention" below.

The mean side exists because bedcosmo has no differentiable `f_sigmar`/`m`;
together the two emulators define a per-tracer Gaussian ShapeFit likelihood.

Parallel to the production BAO pipeline in `../bao/` and built on its shared
survey-physics machinery, imported from `bao/core.py`. A change there can move
these labels too, so run both regression harnesses across it.

---

## Module layout

```
core.py                  constants + cosmology mapping + FS band kernel +
                         build_shapefit_likelihood (imports bao/core.py machinery)
fourier_space.py         Fisher → 4×4 (qiso,qap,df,dm) → physical basis →
                         σ/ρ targets; run_fisher; spawn workers (covar + mean)
generate_covar_data.py   covar training-data CLI (per tracer)
generate_mean_data.py    mean training-data CLI (per tracer)
generate_training_data.sh  all-tracer driver, --quantity covar|mean,
                           one shared auto-versioned v{N} folder
window_matrix.py         DR1 survey window matrices on the fit grid (fit_wmatrix)
theory_error.py          theoretical-error covariance (off in the labels)
regress_sigmas.py        bit-exact dump/compare regression harness
validate_forecast.py     fiducial σ table, σ(N) scaling, damping, kmax
validate_mean.py         mean-pipeline checks (mapping, AP, shape, covar)
seam_check.py            the mean and covar pipelines agree on what they share
desi_reference.py        DESI 2024 V App. A datavectors + 4×4 covariances,
                         and App. C Table 11 fiducials (the comparison anchor)
dr1_likelihood.py        DR1 compressed ShapeFit likelihood with the mean
                         labels' theory (bedcosmo's tempered DR1 prior)
benchmark_desi.py        one-shot benchmark against DESI DR1 published values
compare_to_desi.py       forecast vs DESI data products (shot, pk, cov, sigma)
comparison_plots.py      sigma / rho / rhomat / mean / score plots vs DESI
cov_three_way.py         data covariance: ours unwindowed, ours windowed,
                         DESI stat-only, DESI syst bundle
dump_fiducial_cov.py     our windowed covariance at the fiducial, per tracer
fid_frame_check.py       fiducial-coordinate labels vs references rebuilt at θ
frozen_kernel_check.py   frozen fiducial kernels vs kernels built at the
                         sampled Ω_m; plot_frozen_kernel.py draws it
mcmc.py                  MCMC on the ShapeFit likelihood, to test the Fisher
                         approximation; run_mcmc_sweep.sh runs it per tracer
                         and seed, mcmc_report.py summarizes the chains
plot_ntracers_dependence.py  how the covar labels respond to N_tracers
plot_nz.py               n(z) per tracer bin, as the pipeline uses it
model_config.yaml        NN hyperparameters, one block per cosmo model and quantity
```

Dependency direction: `core.py` → (`bao/core.py`, `util.py`); `fourier_space.py`
→ `core.py`; the generators/harnesses sit on top.

---

## Analysis configuration (decisions)

| choice | value | why |
|---|---|---|
| Template | `ShapeFitPowerSpectrumTemplate(apmode="qisoqap", with_now="peakaverage")`, fiducial at the sampled cosmology | `with_now` MUST be explicit — but here the value is `peakaverage`, not BAO's `wallish2018`: REPT overwrites this argument unconditionally, and DESI's full-shape baseline IS REPT, so `peakaverage` is what they ran. `dn` stays fixed — un-fixing it changes the definition of `m`. The template sits at the sampled cosmology, not at DESI's fiducial; `fourier_space.fixed_template_fisher` computes the other convention. |
| **Theory** | **`REPTVelocileptorsTracerPowerSpectrumMultipoles`** (pluggable `theory_cls`) | **This is DESI's own baseline** — 2024 V Sec. 4.7 item 2, *"We select velocileptors with its EPT option as our baseline choice"*. Kaiser remains available but is a different model, not an approximation: it under-reports σ by 1.6–2.1× and inverts two ρ signs on every tracer. REPT's one-loop terms are also the one source of forecast failures inside the domain: at high power and near-unity bias they outgrow the tree level and the windowed covariance stops being positive definite. Kaiser, at tree level, never does. The loop-validity k_max below is what keeps those points labeled. |
| Nuisances | `prior_basis='physical'` → b1p, b2p, bsp, alpha0p, alpha2p, sn0p, sn2p — all Schur-marginalized | Matches DESI Table 4 **exactly**, including prior widths. `prior_basis='physical'` is what puts SN0 in units of 1/n̄ and SN2 in f_sat σ_v²/n̄, which is DESI's normalization. Per-tracer preset (fsat, sigv) resolved by `core.default_theory_kwargs` from `tracers.yaml`. |
| Fit range | ells (0, 2), klim `[0.02, 0.2, 0.005]`, shortened per sample by the loop-validity k_max below | Matches DESI: Sec. 4.7 item 3 drops the hexadecapole deliberately ("it causes stronger prior weight effects"), and item 4 sets 0.02 < k < 0.20. |
| Loop-validity k_max | the fit range ends where the one-loop share r = \|P0_1loop/P0_tree\| of the covariance's theory has spent a budget, ∫ [(r/`core.LOOP_TAU`)^`LOOP_POWER` + ε] dk = `LOOP_BUDGET` (τ = 0.5, power 8, budget 0.02, ε half the budget over the full range; `core.loop_valid_kmax`), floored at 0.035; labels interpolate the 4x4 between the two whole-bin builds around it (`fourier_space.loop_valid_cov_phys`) and record it per row as the extra `kmax_eff` | At high power and near-unity bias the one-loop terms outgrow the tree level, P0 turns negative inside k < 0.2 and the windowed covariance is not positive definite: the generator had a hole there. DESI's k_max = 0.2 is set for σ8 ~ 0.8, where r peaks at 0.11–0.41; the fiducial keeps 0.2 exactly. A budget rather than a cut at the first k where r reaches τ: r is often a bowl that peaks near k ~ 0.15 and falls back, and a first-crossing cut jumps between the peak and 0.2 as the peak passes τ. The budget moves k_max continuously, no faster than |dk_max/dln(loop amplitude)| = 2.8. The covariance is always built on the k ≤ 0.2 kernels and sliced, which is exact. Applies to the windowed REPT cell; `run_fisher(loop_tau=None)` turns it off. |
| Galaxy bias | the b1 that gives the sampled matter field the galaxy power DR1 measured (`clustering.galaxy_bias`, `data/dr1/clustering_amplitude.csv`), whatever `N_tracers` is | `N_tracers` counts the fibers spent on a fixed set of targets, so it changes the shot noise and the weights, not which halos the galaxies live in. The galaxy power is an observation, so it is held fixed as A_s, the shape of P(k) and growth move. Under REPT only `b1p` is set, so the labels use nothing from the halo model. |
| Tracers | BGS, LRG1, LRG2, **LRG3**, ELG2, QSO | **LRG3 is LRG-only, not LRG3+ELG1.** ELG1 failed DESI's pre-unblinding fiber-collision tests for growth-rate measurements and is excluded from full shape, while remaining in the BAO analysis. `tracers.yaml` is analysis-scoped for exactly this reason. No Lya. |
| Recon | none (pre-recon everywhere) | Full shape is a pre-recon analysis: no Σ_post, no smoothing_scale/bias_recon, no shifted-random shot term. |
| Damping | `theory_fiducial_params` per theory; under REPT only `b1p` is set | The BAO de-wiggling scales must NOT be fed into a full-spectrum Gaussian damping — doing so drove P2 negative above k≈0.155. `float_sigma_damp` is a no-op under REPT, which has no `sigmapar`. |
| Broadband | none polynomial; the EFT counterterms and stochastic terms above ARE the small-scale freedom | DESI full-shape has no polynomial broadband either. Do not graft the BAO `pcs` basis onto FS, and do not tune nuisance choices to close the ratio to DESI (that only cancels one error against another). |
| Window | **the DESI survey window, on by default** | The window is part of the measurement, not an option. The generator always uses thecov's windowed covariance AND the matching window matrix on the theory together — the production cell, D_J **0.828** against **1.448** for no window at all. ⚠ Setting `windowed_cov` ALONE is the *worst* corner (windowed covariance, unwindowed derivatives, D_J 1.572); the builder refuses it unless asked. |
| Cosmology basis | `omega_cdm, omega_b, h, ln10A_s, n_s` (+ `w0`, `wa`) | Full shape constrains the P(k) shape/amplitude — no (Om, hrdrag) compression. No Ω_k models yet. |
| Domain constraint | derived Ω_m ∈ [0.01, 0.99] (`core._check_omega_m`, fail-fast) | The raw omega box reaches Ω_m ~ 17; under the current priors about 62% of draws are out of domain and rejected before any CLASS init (acceptance about 38%). Inside the domain, forecasts that fail would leave a hole the emulators extrapolate across, and the generator's failure count does not separate them from domain rejections: compare a run's acceptance with the domain fraction its priors imply. **The bedcosmo prior must carry the same constraint.** |
| FS band kernel | `dF/dk ∝ k²` over [0.02, 0.2] | Replaces the BAO Silk kernel in the FKP V_eff → n_eff mapping and the z_eff weight. |
| Fiducial cosmology | cosmoprimo `("DESI", …)` = AbacusSummit c000 | DESI 2024 V Table 6 row 1; Sec. 4.7 item 10 uses this one cosmology as BOTH grid and template cosmology. Verified: our fiducial distances reproduce their Table 11 to ≤0.13%. |
| Cov | thecov survey-kernel covariance (SSC dropped). `run_fisher(windowed_cov=False)` gives the unwindowed Gaussian FKP-effective-volume + SSC | Shared `bao/core.py` machinery; recon-shot term dropped (pre-recon). Windowed needs kernels on disk for the tracer at N=1.0 on the kmin=0.01 grid, and raises rather than falling back. |

**Target contract.** `TARGET_NAMES` = 4 `sigma_*` + 6 `rho_*`. The name
prefixes are load-bearing: `util.transform_emulator_targets_*` and the
bedcosmo decode guards dispatch on them. Pairwise ρ-clamps only guarantee PSD
per 2×2 block, so bedcosmo floors the eigenvalues of each tracer's assembled
4×4 correlation (`_SHAPEFIT_CORR_EIG_FLOOR` in `num_tracers/experiment.py`).

**Physical basis.** desilike varies `(qiso, qap, df, dm)`;
`f_sigmar = df · f_sigmar_fid` and `m = m_fid + dm`, so the Jacobian is
`diag(1, 1, f_sigmar_fid, 1)`.

**`m` follows DESI's convention — no conversion needed.** The mean emulator
emits DESI's Eq. (4.9) shape parameter, which multiplies the fiducial template
so `m = 0` means no shape change. Verified: the generator returns
m = −4.5e−05 at the DESI fiducial cosmology.

⚠ Watch the naming collision: **desilike's `m` is a different quantity** — the
absolute log-slope of the de-wiggled spectrum at k_p, ≈ −0.5775 — and desilike's
`dm = m − m_fid` is what equals DESI's m. The mean worker therefore reads
`extractor.dm` into a target named `m`. Emitting the deviation also keeps the
theory-dependent `m_fid` out of the interface entirely (REPT's attached template
reports −0.6699 where the extractor says −0.5775). σ is offset-invariant, so the
covar targets `sigma_m` / `rho_*_m` are unaffected and consistently named.

Note the training box reaches m ∈ [−10.4, +3.7] because the Ω_m prior spans
shapes far from the fiducial; DESI's measured values are ~0.05.

---

## Environment

```bash
cd ~/tracer-forecast-emulator/src/tracer_forecast_emulator/shapefit
LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \
  ~/miniconda3/envs/emulator/bin/python <script.py> [args]
```

`SCRATCH` must be set. Pinned deps: desilike @ `4cfd6bec`, cosmoprimo @
`1b100803`, `lsstypes` (install from SHAs, never bare `main`). `velocileptors`
provides both the REPT theory and the 1-loop displacement variances.

---

## 1. Emulator training data

```bash
# all 6 tracers -> next free v{N}
./generate_training_data.sh --quantity covar --cosmo-model base --n-samples 512
./generate_training_data.sh --quantity mean  --cosmo-model base --n-samples 512

# one tracer into an existing version
./generate_training_data.sh --quantity covar --version 1 --tracers LRG3
```

- Output: `$SCRATCH/tracer-forecast-emulator/shapefit/training_data/dr1/{cosmo_model}/{covar|mean}/v{N}/{tracer}_{train,test}.npz`.
  Note this is **6 levels deep** — a shallow `find` will miss it.
- `--cosmo-samples NPZ` (both generators) draws the cosmology from a
  prior-sample file instead of the box, e.g. bedcosmo's tempered DR1
  ShapeFit chain; N_tracers stays a Latin hypercube. `--cosmo-uniform-fraction` mixes in uniform rows over the
  box. `bao/core.InputSampler` holds the mechanism, shared with bao's generator.
- `--n-samples` is *accepted* rows; the generator redraws against the ~38%
  Ω_m acceptance, so it costs attempts, not samples.
- `--maxtasksperchild` defaults to 50. **Do not disable it** — the covar
  workers leak and a wide pool has OOM-killed the box.
- `covar` generation is resumable (mechanism in `bao/README.md`):
  rows go to `{save_path}/{tracer}_partial.npz` as they finish, and a killed
  run is continued by rerunning the same command with `--resume`.
- The `N_tracers` box comes from `util.ntracers_range`. **Never hardcode N.**
- REPT dominates the cost of a row. A row whose loop-validity k_max falls
  below 0.2 costs up to three builds (the full range and the two bin edges
  around its k_max).

### Coordinates and the label convention

- **Labels are forecast in DESI's fiducial coordinates** (quantity `covar`):
  the frozen thecov kernels and the
  window matrix are fiducial geometry, so they are exact there. The template
  stays at θ; θ's field is seen through the AP dilation q' = D_θ/D_fid at
  z_eff (`core.fiducial_dilation`), so the data vector, the covariance's
  theory and the Fisher are all the REPT model at qiso', qap'. REPT applies
  the full AP map, Jacobian included, so that model *is* θ's field in
  fiducial coordinates. The generator has no other coordinate system; θ's
  own (q = 1, `coords='theta'` in the library) agrees at the fiducial and
  mixes the fiducial-geometry kernels with θ's coordinates away from it. Checked
  against an explicit AP remap of θ's spectrum for q' between 0.61 and 1.8
  (≤4e-3 of P0); the `base_w_wa` prior reaches q' ≈ 0.35–2.8.
- **σ and ρ are of the mean labels' quantities** (`core.mean_convention`,
  applied by `fourier_space._sf_fisher_reduction`). The Fisher varies the
  template's (qiso, qap, df, dm); the map to DESI's (qiso, qap, f_sigmar, m)
  of θ is a rescale of the q's by q_DESI(θ)/q_center (r_d-normalized), DESI's
  f_sigmar at θ (σ_r at 8 r_d,θ/r_d,fid) times exp(c j_m dm), and m's slope
  transfer j_m = sech²(a ln s), s = r_d,θ/r_d,fid. Every factor is 1 at the
  fiducial and can be far from it elsewhere (the harness records them as
  `to_mean_*`). `f_sigmar_ref` in
  `run_fisher`'s output is the f_sigmar σ(f_sigmar) is an error on.
- The regression harness dumps the `covar/` arm with the template-basis 4×4
  (`cov_template`) beside the converted `cov_phys`.
- `fid_frame_check.py` scores both coordinate systems against a forecast
  whose kernels and window are rebuilt from randoms placed at θ, over DESI's
  fiducial-unit fit range, with l = 0, 2 and with the hexadecapole added
  (`score`, then `plot` for the figure). Points are Ω_m values
  (`--omega-m`) or bao's w0/wa points from the tempered `base_w_wa` prior
  (`--points T A B`). Its docstring says what each arm is
  and which inputs it needs.

## 2. Validation against DESI

The external anchor is `desi_reference.py` — DESI 2024 V Appendix A
(ShapeFit-alone datavectors + full 4×4 covariances) and Appendix C Table 11
(fiducial values). Use the **ShapeFit-alone** fits, not the tighter
ShapeFit+BAO ones, since this forecast is power-only.

```bash
python compare_to_desi.py --check shot pk cov sigma --tracers LRG2
python comparison_plots.py                # sigma forecast (the default plot)
python comparison_plots.py all            # sigma / rho / rhomat / mean
python validate_forecast.py --check fiducial
```

The σ forecast is the `sigma` subcommand and the ρ forecast the `rho` one. Both
take `--relative`, and `--cov-series` turns either into a covariance
comparison, color = covariance and shape = estimator:

```bash
python comparison_plots.py sigma --relative \
    --cov-series windowed_conv bundle_full=$LOGDIR/run_desi_full
python comparison_plots.py rho --relative --cov-series windowed_conv
python comparison_plots.py score --cov-series windowed_conv bundle_full=$LOGDIR/run_desi_full
```

`--relative` means `σ/σ_DESI − 1` for σ and the residual `ρ − ρ_DESI` for ρ; a
ratio is not used for ρ because ρ crosses zero and changes sign.

**For current σ/σ_DESI per tracer, run the plot** — `comparison_plots.py
sigma --relative` draws it live, per tracer and quantity; `comparison_plots.py
score` prints the aggregate (mean |σ/DESI−1|, |Δρ| and Jeffreys D_J per
method), which is the number to compare configurations on. Neither reproduces
a 6×4 text grid; read the values off the σ figure. Neither README quotes such
a table: a number pinned in prose ages while the code moves.

Two findings from the unwindowed pipeline are structural rather than numeric:

- The forecast is systematically **tighter** than DESI, and there is **no trend
  with redshift or density** — corr(ratio, z_eff) = −0.128, corr(ratio, n̄P₀) =
  +0.199, and BGS is the worst agreement at the *lowest* redshift.
- Two ρ offsets are systematic across all six tracers: ρ(qap, fσ_r) too strong,
  ρ(fσ_r, m) too weak (ρ is compared as a residual, not a ratio, because it
  crosses zero).

Both were measured without the window and have not been re-measured on the
windowed labels, so treat them as hypotheses there and re-measure before
quoting either the direction or the size.

### DESI's systematic errors

The labels are statistical. DESI also adds systematics to the power spectrum covariance (HOD
and prior-weight effect, window rotation, imaging) and publishes that matrix. What reaches
the parameters depends on the fit, so `tracer_forecast_emulator.desi_syst` interpolates a
table in N_tracers, to add after the emulator:

```python
from tracer_forecast_emulator.desi_syst import add_desi_syst
cov_total = add_desi_syst(cov_stat, "shapefit", "QSO", [qiso, qap, f_sigmar, 1.0], N_tracers=n)
```

`survey/make_desi_syst.py` builds the table: at each count it adds DESI's matrix to the
forecast's own power spectrum covariance and stores the increase of the parameter covariance.
The systematic part changes much less with the count than the statistical one. It is for
DESI's fiducial cosmology only, and it does depend on cosmology, so do not add it to a
covariance at another one. DESI also multiplies its mock covariance by a constant per tracer;
that part is statistical, so it is in neither the labels nor this table.

The **mean** pipeline is separately validated and in good shape: it reproduces
DESI's Table 11 fiducial fσ_s8 to ≤0.4% on four tracers (LRG1 exact to 4
decimals), with LRG3 and QSO off by 0.7% and 4.4% for known sample and z_eff
reasons. qiso/qap reproduce independent distance ratios to 7e−5.

**The σ deficit: the covariance half is settled, the rest is not.** Our `V/N`
= 3595 for LRG2 against DESI's measured `num_shotnoise/norm` = 5229.5, a factor
**1.4545**, is a normalization convention inside thecov's `(P + Pshot)²`, not
the survey geometry; `pk_renorm` (`windowed_cov._desi_shot_renorm`) puts the
shot noise on DESI's normalization. Not the cause, and *not* worth reopening:
the V_eff-vs-I₁₂/I₂₂ definition, mean completeness (both by Cauchy–Schwarz and
empirically), and the area normalizations (the same n̄ construction is shared
with `bao/`).

What remains open is the *theory* side rather than the covariance.

## 3. Regression harness

```bash
python regress_sigmas.py dump --out before.npz    # then change the dep
python regress_sigmas.py dump --out after.npz
python regress_sigmas.py compare before.npz after.npz
```

Exact-equality compare over a fixed 6-tracer × 8-cosmology grid. Run
before/after any desilike/cosmoprimo/scipy/numpy change — these outputs are
emulator training labels. `compare baseline <dump>` compares against the
newest `baseline_*.npz` in `util.regress_dumps_dir("shapefit")`, under `$SCRATCH`.
**Always verify a new baseline is reproducible** by dumping twice and comparing
— that bit-exactness is the harness's entire purpose.

---

## Follow-ups

- Ω_k cosmology models; DR2 anchoring (the `tracers.yaml` `overrides`
  mechanism is wired but unpopulated); a DESI FS systematic-error layer.
- MCMC cross-check of the Fisher σ, tracer by tracer, with `mcmc.py` /
  `run_mcmc_sweep.sh` (summarized by `mcmc_report.py`).
- Cosmetic: `plot_rho_matrix` / `rhomat` / `shapefit_rho_matrix_vs_desi.png`
  now plot covariance, not correlation — the names are misnomers.
