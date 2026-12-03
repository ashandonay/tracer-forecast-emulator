# `plotting/` — shared figures for the BAO and ShapeFit analyses

Both analyses draw the same figures from different numbers. The drawing lives
here once; each pipeline supplies its own data. This package is
`tracer_forecast_emulator.plotting`, at `src/tracer_forecast_emulator/plotting/`.

**Import rule.** Nothing here may import from `bao/` or `shapefit/`, so the
figures stay analysis-agnostic. Anything analysis-specific is passed *in* by
the caller — see `frozen_kernel.Analysis`.

There are two kinds of thing in here:

| | how you use it |
|---|---|
| `conventions.py`, `closure.py`, `score.py`, `scales.py` | **libraries.** You do not run them. A pipeline's `comparison_plots.py` calls them; you reach them through that CLI. `scales.py` is also imported by the repo-root `eval.py`. |
| `frozen_kernel.py` | **a CLI**, behind two thin drivers: `bao/plot_frozen_kernel.py` and `shapefit/plot_frozen_kernel.py`. |
| `visualize_training_data.py` | **a CLI**, run directly against a training-data directory. No driver — it reads the `.npz` files and needs nothing from either analysis. |
| `compare_data.py` | **a CLI**, run directly. Overlay two training-data directories on one targets triangle per tracer (`tab:blue` / `tab:orange`). |
| `compare_emulators.py` | **a CLI**, run directly. Overlay unscaled vs scaled eval-style rel/abs error histograms on a shared test split. Formerly root `compare_scaled_unscaled.py`. |
| `check_nz_scaling.py` | **a CLI**, run directly. Fiducial-cosmology sweep of emulator targets vs `N_tracers`, via `util.get_pipeline` (bao config/fourier/fourier_thetacoords/covar; shapefit fourier→covar). Per-tracer grid, or a one-σ-per-tracer talk layout; opt-in DESI DR1 and emulator overlays. |

The library functions write to whatever `out_path` the caller gives them; every caller in this repo builds that from `util.plots_dir()`, which is also where `plot_frozen_kernel.py` writes.

## Environment

Run from the analysis directory, in the emulator env:

```bash
cd ~/tracer-forecast-emulator/src/tracer_forecast_emulator/bao   # or shapefit/
~/miniconda3/envs/emulator/bin/python comparison_plots.py forecast
```

`bao/comparison_plots.py`'s own usage line prepends the env's libstdc++:

```bash
LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH ~/miniconda3/envs/emulator/bin/python comparison_plots.py forecast
```

It is not optional. `import comparison_plots` happens to succeed without it,
but `config_space` does not — `scipy.optimize` pulls in `_highspy`, which dies
with `GLIBCXX_3.4.29 not found`, and torch fails the same way at 3.4.30. Which
paths hit it is not predictable from the command line, so always set it.

`$LOGDIR` in the ShapeFit examples below is
`~/scratch/tracer-forecast-emulator/shapefit/logs`.

---

## `conventions.py` — glyphs, sizes, draw order

No functions to run; a pipeline imports the constants so a BAO figure and a
ShapeFit figure decode the same way.

| estimator | glyph | fill | constant |
|---|---|---|---|
| Fisher | `o` | open | `MARKER_FISHER`, `MS_FISHER` = 8.0, `LW_FISHER` = 1.5 |
| MCMC | `D` | filled | `MARKER_MCMC`, `MS_MCMC` = 6.0 |
| DESI | `x` | — | `MARKER_DESI`, `MS_DESI` = 7.5, `LW_DESI` = 1.6 |

Colour is the other axis and is *not* set here: it carries the covariance or
the tracer, per figure (tracers: `util.TRACER_COLORS`). Fisher variants — the
same forecast under a different covariance or window — keep the Fisher ring and
separate by colour.

Draw order, highest last: `Z_DESI` 6, `Z_MCMC` 5, `Z_FISHER` 4, `Z_ERRORBAR` 3.

`area(ms)` converts a marker **diameter** (matplotlib `ms=`) to the **area**
`ax.scatter` wants, so both APIs quote one number.

---

## `closure.py` — the stacked-panel closure figure

Panels stacked over a shared tracer axis; colour = covariance, shape =
estimator. Closure in this repo's sense — the loop closes, the same DR1 data
behind both sides — **not** DESI's mock-recovery sense, and nothing here is a
recovery test against a known truth.

### How to reach it from the CLI

```bash
# BAO — bao/comparison_plots.py
python comparison_plots.py forecast                       # config frame (default)
python comparison_plots.py forecast --space fourier
python comparison_plots.py forecast --space fourier --windowed
python comparison_plots.py forecast --relative
python comparison_plots.py forecast --space fourier --windowed --cosmology dr1_map

# ShapeFit — shapefit/comparison_plots.py
python comparison_plots.py sigma                          # default subcommand
python comparison_plots.py sigma --windowed
python comparison_plots.py sigma --desi-cov
python comparison_plots.py sigma --relative --cov-series windowed_conv bundle_full=$LOGDIR/run_desi_full
```

**BAO `forecast` flags**

| flag | effect |
|---|---|
| `--space {config,fourier}` | which frame. Default `config`. |
| `--relative` | plot the deviation from DESI rather than the value. DESI becomes the zero line. |
| `--windowed` | *fourier only.* Convolve the analytic series with DESI's survey window — thecov kernels for the covariance, pypower wmatrix for the derivatives. Raises rather than falling back when a tracer has no cached kernel. |
| `--desi-kcov` | *fourier only.* Add DESI's own k-space covariance as a third series (pre-recon, forces kmax = 0.20 on every series, drops MCMC). |
| `--m-projected` | *fourier only.* Restore the `bundle` series via `M^T cov_xi^-1 M`. |
| `--cosmology {fiducial,dr1_map}` | evaluate BOTH Fisher and MCMC here. **Moves every sigma by ~19%** and appears in the title and filename. |
| `--mcmc-dir DIR` | a specific sweep directory. Default: newest whose windowed flag matches. |

**ShapeFit `sigma` flags**

The default series is `windowed_conv` — thecov's windowed covariance with the
derivatives convolved by the matching window, the production cell — and the
MCMC it pairs with must be windowed too. `generate_covar_data.py` and
`run_mcmc_sweep.sh` default to the same pair, so labels, chains and this figure
are one experiment.

| flag | effect |
|---|---|
| `--relative` | as above. |
| `--windowed` | adds a **diagnostic** series: thecov's windowed covariance against *bare* derivatives. That is the worst cell (D_J 1.572, against 1.448 for no window at all and 0.828 for the default), so despite the name it is not an upgrade on the default — it is the half-window cell, kept to show what the window on the derivatives is worth. |
| `--desi-cov` | add the covariance swap — our forecast with DESI's covariance substituted. |
| `--cov-series NAME[=MCMC_DIR] ...` | draw several covariances on one axis instead of the pipeline default alone. Names are the keys of `_COV_SERIES`. `=MCMC_DIR` attaches that series' chains; without it the series is Fisher-only. |
| `--theory {kaiser,rept,...}` | template. Default `rept`. |
| `--mcmc-config {marg,plain}` | which chain config to read. |
| `--fisher-cosmo {desi,fiducial,chains}` | where the Fisher half is evaluated. |
| `--mcmc-dir DIR` | a specific sweep. **Default: the newest complete sweep in DESI's configuration whose window matches the Fisher** — `cosmology dr1_map`, covariance pinned at the fiducial, and the same windowing as the series it is drawn against, all read from each sweep's recorded `RUN.md` rather than a hardcoded name. If nothing matches, **no MCMC series is drawn** and the reason is printed: the window is worth 20-30% on sigma, more than the estimator effect the pairing exists to show, so a mismatched pair would be worse than none. Falls back to the legacy `logs/shapefit_mcmc_*.json` glob only if that is all there is; it unions every run ever written and can put stale markers on a figure. The source is printed in every case — read it before believing the figure. |
| `--tracers ...` | subset. |

### Calling it directly

```python
from plotting.closure import Panel, Series, closure_figure

closure_figure(panels, tracers, series, reference, out_path, ...)
```

| positional | meaning |
|---|---|
| `panels` | the rows, as `Panel(key, ylabel, correlation=False)`. |
| `tracers` | the x axis, in order. |
| `series` | one `Series` per covariance. |
| `reference` | DESI, keyed `[tracer][panel key]`. |
| `out_path` | where the PNG goes. |

| keyword | default | meaning |
|---|---|---|
| `display` | `None` | `{tracer: label}` for the x ticks. |
| `title` | `""` | `axes[0]` title. |
| `reference_label` | `"DESI published"` | legend entry for the reference. |
| `reference_name` | `"DESI"` | used in the relative-mode y labels. |
| `relative` | `False` | deviation instead of value. |
| `rel_band` | `None` | overrides `REL_BAND` = `{"scale": 10.0, "corr": 0.05}`, the shaded band's half-width. |
| `annotate` | `None` | two point clouds as `[(series index, "fisher"\|"mcmc"), ...]` whose ratio to the reference is printed, first offset left, second right. Ignored in relative mode. |
| `legend_fontsize` | `7` | |
| `legend_loc` | `"upper right"` | |
| `dpi` | `160` | |

`Panel(key, ylabel, correlation=False)` — `correlation=True` makes relative mode
take a plain **difference** rather than a percentage, and skips the anchor at
zero. A ratio for rho is meaningless: DESI's ρ(D_H, D_M) is −0.461, so "10%" is
0.046 and a sign flip inverts the reading.

`Series(label, colour, fisher={}, mcmc={})` — both keyed `[tracer][panel key]`;
an `mcmc` entry is `(value, seed rms)`. A Fisher-only series leaves `mcmc`
unset and gets no diamond and no MCMC legend entry. **A series is drawn, and
appears in the legend, only where it has finite values** — that is what stops a
gathered-but-empty series advertising itself over a panel showing nothing.

---

## `score.py` — the two-panel Jeffreys-divergence figure

Left: the covariance choice, ranked, both estimators per series. Right: the
estimator effect per tracer, Fisher → MCMC joined by an arrow.

### How to reach it from the CLI

```bash
# BAO
python comparison_plots.py score --space config
python comparison_plots.py score --space fourier --windowed
python comparison_plots.py score --space frames        # config vs windowed-fourier, Fisher only

# ShapeFit — needs --cov-series
python comparison_plots.py score --cov-series windowed_conv=$LOGDIR/run_ours_win bundle_full=$LOGDIR/run_desi_full
```

BAO `score` takes `--space {config,fourier,frames}`, plus the same
`--desi-kcov`, `--m-projected`, `--windowed`, `--cosmology` and `--mcmc-dir` as
`forecast`. ShapeFit `score` takes `--cov-series`, `--theory`, `--mcmc-config`
and `--fisher-cosmo`.

### Calling it directly

```python
from plotting.score import ScoreRow, score_figure, dj_equiv_sigma

score_figure(rows, per_tracer, tracers, out_path, suptitle=..., left_title=...)
```

| argument | default | meaning |
|---|---|---|
| `rows` | — | `ScoreRow` list. Sorted here by the best estimator each offers, so callers need not pre-rank. |
| `per_tracer` | — | `{row label: {tracer: (fisher, mcmc)}}` for the right panel. A row missing from it draws nothing there. |
| `tracers` | — | x order for the right panel. |
| `out_path` | — | where the PNG goes. |
| `suptitle` | *required* | figure title. |
| `left_title` | *required* | left panel title. |
| `right_title` | `"Estimator effect, per tracer"` | |
| `xlabel` / `ylabel` | `"$D_J$ vs DESI DR1 ..."` | |
| `display` | `None` | `{tracer: label}`. |
| `dpi` | `140` | |

`ScoreRow(label, colour, fisher, mcmc=None, note="", hatched=False)` —
`mcmc=None` draws a single bar instead of a pair. `note` is appended to the bar
text and `hatched` widens and hatches a lone bar: both exist so a bar that is
**not comparable** to the others — a different cosmology, a shorter set of bins
— says so on the figure instead of sitting silently in the same ranking.

`dj_equiv_sigma(dj, k)` — inverts `D_J = 0.5 k (c² + 1/c² − 2)` to the uniform
sigma error that alone would produce that `D_J`. A reference point only: it maps
a scalar to a scalar, so it cannot say how much of a `D_J` is scale and how much
is orientation.

---

## `scales.py` — data-driven axis scales

No functions to run. Decides `log` / `symlog` / `linear` per axis from the data's
dynamic **range**, not its sign, so a five-decade sigma and a bounded rho can sit
in the same figure and each get the right axis.

| function | notes |
|---|---|
| `pick_scale(vals, min_decades=2.0)` | the decision. Log/symlog only when \|value\| genuinely spans `min_decades`, measured from the 2.5-97.5 percentile so one near-zero sample cannot force a spurious log axis. |
| `robust_linthresh(vals)` | symlog linthresh from the 10th percentile of \|nonzero\|, not the min. |
| `log_bins(vals, n_bins=30, min_decades=2.0)` | histogram edges matching the chosen scale. |
| `set_log_or_symlog(ax, axis, vals, min_decades=2.0)` | applies it to a live axis. |

It lives here rather than in a caller because `eval.py` and
`visualize_training_data.py` both need the decision, and two figures that
disagree about whether an axis is log cannot be read side by side.

---

## `visualize_training_data.py` — training-set diagnostics

Triangle plots of a generated emulator training set (and, with `--sample-source`,
each target against `Om` colored by where each row's cosmology came from), written **into the dataset**
at `<data_dir>/diagnostics_plots/`, so they travel with the `.npz` files they
describe. The subdirectory keeps them out of the `*_train.npz` glob that
discovers training data.

```bash
python plotting/visualize_training_data.py $SCRATCH/.../training_data/dr1/base/config/v5
python plotting/visualize_training_data.py <dir> --color-by-params
python plotting/visualize_training_data.py <unscaled dir> --split test --sample-source
```

| flag | default | effect |
|---|---|---|
| `--split {train,test}` | `train` | which split to read. |
| `--out DIR` | `<data_dir>/diagnostics_plots` | where the figures go. |
| `--color-by-params` | off | also write `{tracer}_{param}.png` per input parameter, points coloured by it and the 1D panels stacked by its equal-count quantile groups. Default writes only the plain `{tracer}.png`. |
| `--inputs` | off | also write `{tracer}_inputs.png`, the same triangle of the input parameters. |
| `--sample-source` | off | also write `{tracer}_sample_source.png`: each target against `Om`, colored by whether the row's cosmology came from the cosmology-sample file or the uniform draw over the prior box (`from_cosmo_samples`, which bao generation records when it reads a sample file), plus one panel per other cosmology input colored by that input. Skipped, with a message, for a split without `from_cosmo_samples`. Run it on the unscaled dataset to see the labels as generated. |
| `--iqr-clip K` | `3` | clip each axis to `K*IQR` past the quartiles, computed in that axis's own scale space. `0` disables. |
| `--min-decades F` | `2` | passed to `scales.pick_scale`. |

Off-range points are **not dropped**: scatter points are clamped to the frame and
drawn as a red `x`, and a diagonal's overflow piles into the edge bin, which is
shaded red and labelled with its count. A diagnostic that hid its outliers would
defeat its own purpose — the fence exists so the bulk stays readable, not so the
tail disappears.

---

## `compare_data.py` — two training sets on one triangle

Overlays targets from two `{TRACER}_{split}.npz` directories with the same fencing /
axis rules as `visualize_training_data.py`. Series colours match
`compare_emulators.py`: `tab:blue` = first dir, `tab:orange` = second.
Schemas must match per tracer; a `scale_info.json` (if present) is inverted so
scaled rewrites plot in physical units.

```bash
LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \
  ~/miniconda3/envs/emulator/bin/python plotting/compare_data.py \
  $SCRATCH/tracer-forecast-emulator/bao/training_data/dr1/base/fourier_thetacoords/v2 \
  $SCRATCH/tracer-forecast-emulator/bao/training_data/dr1/base/config/v5
.../python plotting/compare_data.py DIR_A DIR_B --tracers LRG2 --split test
```

Output per tracer (via `util.plots_dir()`):

```
bao_compare_data_{tracer}_{label_a}_vs_{label_b}.png
```

Labels default to the last two path segments (`fourier_thetacoords/v2`, `config/v5`).
Axes are **linear by default** — IQR fencing frames the bulk so multi-decade
sigmas stay readable without log; pass `--auto-scale` for the old
`pick_scale` behaviour.

---

## `compare_emulators.py` — two-emulator head-to-head

Scores two checkpoint families on the **same** held-out test split (the
unscaled dataset's `{tracer}_test.npz`) and writes eval-style error histograms
with two overlaid series: `tab:blue` = unscaled, `tab:orange` = scaled.
Predictions go through `util.decode_and_unscale`, so a model trained on
`scale_data.py` targets is still compared in physical units.

```bash
LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \
  ~/miniconda3/envs/emulator/bin/python plotting/compare_emulators.py
.../python plotting/compare_emulators.py --tracers LRG2 ELG2
```

Defaults point at bao `fourier_thetacoords/v2` vs `fourier_thetacoords/v2_sigma_hrdrag_scaled`. Output
per tracer (via `util.plots_dir()`):

```
bao_compare_emulators_{tracer}_rel.png
bao_compare_emulators_{tracer}_abs.png
```

Dashed vertical lines are the per-series medians. The printed "median phys err"
uses `util.emulator_per_target_error` (relative for `sigma_*`, absolute for
`rho_*`) — the same physical score `train.py --select-metric sigma` and
`eval.py`'s triangle severity use.

---

## `check_nz_scaling.py` — fiducial σ(N) via the real generator

Sweeps `N_tracers` at the DESI fiducial cosmology and plots every emulator
target. Each point is `util.get_pipeline(...).ground_truth_fn`, so the curves
cannot drift from the path training / eval use. Cosmology comes from
`util.fiducial_sample`.

```bash
LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \
  ~/miniconda3/envs/emulator/bin/python plotting/check_nz_scaling.py \
  --analysis bao --space fourier
.../python plotting/check_nz_scaling.py --analysis bao --space config --tracers LRG2
.../python plotting/check_nz_scaling.py --analysis shapefit --space fourier --n-points 9
```

| flag | default | effect |
|---|---|---|
| `--analysis {bao,shapefit}` | required | which pipeline; both only with `--layout talk`. |
| `--space` | required | bao: `config` / `fourier` / `fourier_thetacoords` / `covar`; shapefit: `fourier` or `covar` (both → windowed `covar`). With two analyses, `bao=X shapefit=Y`. |
| `--tracers` | all for analysis | subset; filename gets `subset_tag`. With two analyses, each keeps only its own bins. |
| `--n-points` | `9` | geomspace over `ntracers_range`. |
| `--workers` | `1` | spawn pool size (`maxtasksperchild=8`). |
| `--no-guides` | off | drop the per-curve `1/√N` guides on sigma panels. |
| `--matched-ylim` | off | fixed per-tracer y ranges (bao config ↔ fourier side by side). |
| `--n-extend F` | `1` | sweep `[lo/F, hi·F]` instead of the box exactly, so `--shade-box` has something outside it. |
| `--desi` | off | DESI DR1 **stat-only** σ as an `x` at `N/N_DR1 = 1` (adds `N_DR1` to the grid). |
| `--emulator SPEC` | off | overlay a trained checkpoint set over the same sweep. |
| `--shade-box` | off | shade each tracer's training `ntracers_range` box (talk layout: always on). |
| `--layout {grid,talk}` | `grid` | see below. |
| `--bao-sigma {DV,DH,DM}` | `DV` | talk layout: the one BAO σ per tracer. |
| `--shapefit-sigma {qiso,qap,f_sigmar,m}` | `f_sigmar` | talk layout: the one ShapeFit σ per tracer. |
| `--absolute` | off | talk layout: absolute σ instead of `σ / σ(N_DR1)`. |
| `--no-box` | off | talk layout: omit the training-N rug. |
| `--cache-dir DIR` | `$SCRATCH/check_nz_scaling_cache` | where sweeps are saved and re-read. |
| `--refresh` | off | recompute the sweep and overwrite its cache entry. |
| `--no-cache` | off | neither read nor write the cache. |

Output (via `util.plots_dir()`):

```
{analysis}_{space}_ntracers_scaling.png
{analysis}_{space}_ntracers_scaling_{subset}.png
{analysis}_{space}_ntracers_scaling[_desi][_emu-{version}][_box][_ext{F}][_{subset}].png
{analysis}_{space}[_{analysis}_{space}]_ntracers_talk_{sigma}[_...][_abs][_desi][_emu][_ext{F}].{png,pdf}
```

The overlays name themselves in the filename, so a decorated run never
overwrites the plain figure, and with none of them set the plain figure is
unchanged.

**Grid layout** (default). One panel per tracer in a **2×3** grid (for the usual
six bins). σ curves are coloured by component (DH / DM / DV, or the shapefit σ
set); ρ is omitted. x is `N / N_DR1`. Dotted / long-dash guides are `∝ 1/√N`
and `∝ 1/N`. Overlays keep the component colour: emulator is a dashed line
through open squares, DESI an `x`, the box a grey band.

**Talk layout.** One panel per analysis, one representative σ per tracer, every
tracer on one log-log axis in its `util.TRACER_COLORS` colour. `--analysis` may
name both analyses, with `--space` given per analysis:

```bash
.../python plotting/check_nz_scaling.py --layout talk --analysis bao shapefit \
  --space bao=config shapefit=fourier --desi --workers 24
.../python plotting/check_nz_scaling.py --layout talk --analysis bao shapefit \
  --space bao=fourier shapefit=fourier --desi \
  --emulator bao=v3_sigma_hrdrag_scaled shapefit=v4 --workers 24
```

- Normalised by default: every series — forecast, emulator and DESI — is divided
  by the **live forecast** at `N_DR1`. So all forecast curves pass through
  (1, 1), and the emulator and DESI read as offsets from it. The single dotted
  line is `∝ N^{-1/2}` through (1, 1). `--absolute` drops the normalisation
  (and draws each tracer's own `1/√N` guide through its DR1 point instead).
- BAO `DV` on an anisotropic bin is the AP combination of the emulator's
  (σ_DH, σ_DM, ρ) at the forecast's own fiducial D/r_d at that N
  (`util.sigma_dv_over_rd`, the formula `fourier_space._cov_to_sigma_triplet`
  uses). BGS and QSO are isotropic fits that carry only σ(D_V), so a `DH`/`DM`
  choice falls back to D_V there and the legend says so.
- The training box is a rug of bars along the bottom, one per tracer; six
  overlapping bands would read as one grey smear.
- The DESI `x` takes the tracer's colour, not the black of
  `conventions.py`: every tracer's reference sits at x = 1, and a black stack
  could not be told apart. Shape still says *which estimator*.
- Writes a `.pdf` beside the `.png` for slides.

**DESI reference** (`--desi`, `util.desi_dr1_stat_sigmas`). Each tree's
`desi_reference` is the source. BAO: the bao-recon **stat-only** σ_q converted
with *our* fiducial D/r_d at `N_DR1` (`_recon_sigmas`), so DESI and the forecast
share the denominator and their ratio is σ_q against σ_q. ShapeFit: DESI 2024 V
Appendix A (ShapeFit-alone), `sigma_targets`; DESI's fractional σ(f σ_s8) is put
back on our scale with our `f_sigmar_fid`, as `compare_to_desi.py` does.
Stat-only on both sides: the emulator predicts σ_stat, and DESI's systematic
layer is applied after it.

**Emulator overlay** (`--emulator`). `SPEC` is a directory of `{tracer}.pt`, or
a version name under `$SCRATCH/tracer-forecast-emulator/{analysis}/models/dr1/base/{quantity}/`;
`analysis=SPEC` per analysis. Which version bedcosmo actually deploys is
bedcosmo's `experiments/num_tracers/emulators.yaml` — read it there, do not
assume. Predictions go through `util.load_model`,
`util.standardize_emulator_inputs` (so a `log_inputs` checkpoint gets log
inputs) and `decode_and_unscale` (so `scale_expressions` such as
`sigma_*:hrdrag` are divided back out), the path `eval.py` uses. A checkpoint
whose recorded `quantity` differs from the sweep's is refused (the frame trap in
`AGENTS.md`). The overlay is drawn **inside the training box only**: past it the
net extrapolates. The box is the N range the checkpoint records
(`x_train_min`/`x_train_max`), or `ntracers_range` on checkpoints without it;
the talk layout's rug always shows `ntracers_range`. The live curve is today's generator and the emulator learned
labels from the day its dataset was written, so an emulator trained on a
dataset older than a label-moving change (the 2026-08 n(z) rework was one for
BAO) sits off the curve by that shift. That offset is
stale labels, not emulator error: judge a dataset by its date before reading it
as one.

**Sweep cache.** Each sweep is pickled under `--cache-dir`, keyed on what sets
its N rows (analysis, quantity, tracers, `--n-points`, `--n-extend`, whether
`N_DR1` is added), so restyling a figure or adding an overlay reruns no
forecasts. The cache does not track code: the pipeline commit is stored with
each entry and a mismatch is printed, and `--refresh` is how a pipeline change
reaches the figure.

This supersedes the fiducial arm of `bao/plot_nz_cov_scaling.py` and
`shapefit/plot_ntracers_dependence.py` for cross-analysis checks; those scripts
still exist for analysis-local extras (n(z) / nP panels, training-set bands).

---

## `frozen_kernel.py` — the frozen-kernel scaling CLI

Measures what two approximations cost: reusing a kernel built at one **cosmology**
across others, and the block rescale that carries a kernel across **densities**.

Run through the drivers, not directly:

```bash
cd src/tracer_forecast_emulator/bao/   # or shapefit/
python plot_frozen_kernel.py --collect                    # scan, cache, draw
python plot_frozen_kernel.py                              # redraw from cache
python plot_frozen_kernel.py --collect --axis density
python plot_frozen_kernel.py --figure covmatrix --cov-tracer ELG2 --cov-n-factor 0.45
```

| flag | default | meaning |
|---|---|---|
| `--collect` | off | run the scan. Without it the figures are drawn from the cached JSON, and you get `no cached points -- run with --collect first` if there is none. |
| `--refresh` | off | recompute points already cached. |
| `--tracers ...` | the analysis's tracers | subset. |
| `--omega-m ...` | BAO `0.20 0.50 0.65 0.80 0.95`; ShapeFit `0.10 0.20 0.35 0.50 0.80 0.95` | the cosmology grid. |
| `--n-factors ...` | BAO `0.35 0.45 1.35 1.5 1.6`; ShapeFit `0.35 1.5` | the density grid. |
| `--axis {cosmology,density}` | `cosmology` | which sweep. `density` needs kernels **built** at those densities — on the BAO grid `joblist_bao_density.tsv` is what builds them. |
| `--figure {summary,targets,density,covmatrix,all}` | `all` | which figures. `covmatrix` is deliberately **not** part of `all` and skips the cache guard: it rebuilds three covariances from scratch and reads none of the cached scalars. |
| `--cov-tracer` | `LRG2` | tracer for `--figure covmatrix`. |
| `--cov-n-factor` | `0.35` | needs kernels **built** at this density — the figure refuses to draw a rescale against itself. |
| `--cov-quantity {cov,corr}` | `cov` | `cov` shows the rescale error as a percentage, which needs floors where C passes through zero; `corr` shows an absolute Δρ, which needs none but divides the amplitude out. Complementary. |

Outputs, with `prefix` = `bao` or `sf`:

```
{prefix}_frozen_kernel_summary.png     D_J on the data and target covariances
{prefix}_frozen_kernel_targets.png     one row per tracer, sigma left, rho right
{prefix}_density_summary.png           the same two, along the density axis
{prefix}_density_targets.png
{prefix}_{cov|corr}_matrix_{tracer}_n{n}.png
```

### The functions behind it

| function | notes |
|---|---|
| `collect_cosmology(an, tracers, omegas, refresh=False, iso=None)` | frozen / frozen+full against kernels built at that Ω_m. |
| `collect_density(an, tracers, n_factors, refresh=False, iso=None)` | the block rescale against kernels **built** at that density, both arms at the fiducial cosmology so geometry is identical. |
| `figure_summary(an, data, out, axis="cosmology")` | the two D_J panels. |
| `figure_targets_grid(an, data, out, axis="cosmology")` | one row per tracer. |
| `figure_cov_matrix(an, tracer, n_factor, out, *, quantity="cov", lim=None, corr_floor=1e-3, rho_floor=0.02)` | the rescale element by element. Only the **right** panel measures anything, and it must use the `built` arm — differencing production's `C(n=1)` against production's `C(n_factor)` is circular, since `frame_fixed=True` makes both come from the same n=1 kernel. |
| `load(an)` / `save(an, d)` | the JSON point cache at `an.cache`. |

`Analysis` is the per-grid record each driver builds: `name`, `fkc` (that
analysis's `frozen_kernel_check` module), `cache`, `om_fid`, `sigma_labels`,
`rho_labels`, `colors`, `nbarp0`, `channels` (which target indices a record
carries — BAO masks the degenerate channels of a qiso bin, ShapeFit has no such
split), and optional `sigma_colors` / `rho_colors`.
