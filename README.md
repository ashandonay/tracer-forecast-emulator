# tracer-forecast-emulator

This package includes:
- a forecasting pipeline for the measurement errors of DESI's BAO and full-shape
(ShapeFit) analyses as a function of cosmology and number of tracers in each redshift bin
- a framework for training and evaluating neural emulators of the forecast

The forecasts are anchored to DESI DR1's survey geometry and n(z); the emulators
make them cheap enough to evaluate inside a likelihood.

| analysis | quantity | targets (per tracer bin) |
|---|---|---|
| `bao` | `fourier` (default), `config` | anisotropic bins: `sigma_DH_over_rd`, `sigma_DM_over_rd`, `rho_DH_DM`; isotropic bins (BGS, QSO): `sigma_DV_over_rd` |
| `bao` | `lya` | the Lya_QSO bin, same anisotropic triplet |
| `shapefit` | `covar` (default) | `sigma_qiso`, `sigma_qap`, `sigma_f_sigmar`, `sigma_m` and the six `rho_*` between them, of the quantities `mean` predicts |
| `shapefit` | `mean` (emulator only) | `qiso`, `qap`, `f_sigmar`, `m` |

Every target is dimensionless: σ of a distance ratio (D/r_d) or of a ShapeFit
parameter, and ρ the correlation between two of them.

Tracer bins are DR1's: `BGS LRG1 LRG2 LRG3_ELG1 ELG2 QSO` for bao (plus
`Lya_QSO`), and `LRG3` in place of `LRG3_ELG1` for ShapeFit.

This file is the user's guide. `bao/README.md` and `shapefit/README.md`
document the pipelines and are authoritative for their CLIs. `AGENTS.md`
orients agents working in the repo.

## Install

```bash
conda activate emulator
pip install -e .
```

The forecast pipelines are pinned to desilike @ `4cfd6bec` and cosmoprimo @
`1b100803` (plus `lsstypes`, and `velocileptors` for ShapeFit). **Install them
from those SHAs, not bare `main`.** Neither is on PyPI, and both report version
1.0.0 whatever the commit. The commands are in `bao/README.md`. Training and
evaluation also need `torch` and `mlflow`.

Set `SCRATCH`. All data, models, kernels and runs live under
`$SCRATCH/tracer-forecast-emulator/` (`~/scratch` when `SCRATCH` is unset);
set `TFE_DATA_ROOT` to put the tree somewhere else.
On some machines the env's own libstdc++ must come first:
`export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH` (scipy and torch
fail with `GLIBCXX_… not found` without it).

## Run a forecast

```python
from tracer_forecast_emulator import forecast

forecast("bao", "LRG2", 1.0e6)                                  # DESI fiducial cosmology
forecast("bao", "LRG2", 1.0e6, Om=0.30, hrdrag=100.0)           # -> {'sigma_DH_over_rd': ..., 'sigma_DM_over_rd': ..., 'rho_DH_DM': ...}
forecast("bao", "QSO", 1.0e6, quantity="config")                # -> {'sigma_DV_over_rd': ...}
forecast("shapefit", "LRG2", 1.0e6, omega_cdm=0.115, h=0.68)    # -> 4 sigma + 6 rho
```

`forecast(analysis, tracer, N_tracers, *, quantity=None, **cosmology)` returns
one forecast as `{target_name: float}`, with the same names a trained emulator
of that bin returns.

- `N_tracers` is the absolute number of tracers in the bin.
  `util.ntracers(tracer, "dr1")` gives DR1's count.
- `cosmology` overrides the DESI fiducial (`util.fiducial_sample(analysis)`):
  bao takes `Om`, `hrdrag` (h·r_d in Mpc), `Ok`, `w0`, `wa`; ShapeFit takes
  `omega_cdm`, `omega_b`, `h`, `ln10A_s`, `n_s`, `w0`, `wa`. Anything not given
  stays at the fiducial, and an unknown name raises.
- `quantity` defaults to the one the deployed emulators use: bao `fourier`
  (`lya` for `Lya_QSO`), ShapeFit `covar`.

The first call for a tracer is slower while the pipeline is built; later calls
reuse it.

**Data it needs.** The windowed Fourier forecasts (bao `fourier`, ShapeFit
`covar`) read two precomputed inputs per
tracer from under `$SCRATCH/tracer-forecast-emulator/`: the thecov
survey-window kernels in `{analysis}/thecov_kernels/`, and the window matrix
in `shapefit/window_matrices/`, which both analyses use (`python -m
tracer_forecast_emulator.shapefit.window_matrix --tracers LRG2` builds it).
Those are DR1's. Another release's sit in a subfolder named after it, in both places, and
its `survey_integrals/` tables stand in for the randoms (`survey/README.md`).
If either is missing, the call raises and names the build command (kernels:
`bao/README.md`, `shapefit/README.md`). bao `config` reads DESI's DR1
correlation-function bundles instead. `python -m
tracer_forecast_emulator.init_desi_data` fetches them, and DESI Inputs below
describes what is vendored.

## Use a trained emulator

```python
from tracer_forecast_emulator import predict

sig = predict("path/to/LRG2.pt", {"N_tracers": [3e5, 1e6, 3e6], "Om": 0.3, "hrdrag": 99.0})
sig["sigma_DH_over_rd"]     # shape (3,)
```

`predict(ckpt, inputs)` takes a checkpoint path, or the dict
`torch.load(path, weights_only=False)` returns, and returns `{target_name:
array}` in the units `forecast` returns.

- `inputs` is a dict keyed by the checkpoint's `param_names`, with scalars or
  arrays that broadcast together, or an array whose last axis is
  `param_names` in order. The units are `forecast`'s.
- The outputs are float64, shaped like the inputs' broadcast shape.
- Inputs outside the training box raise an
  `EmulatorExtrapolationWarning`. They are predicted, not clamped.
- Everything the checkpoint records is applied (`log_inputs`, standardization,
  `log_normalize`, `scale_expressions`), so there is nothing to decode by hand.
  `ckpt["param_names"]`, `ckpt["target_names"]` and `ckpt["quantity"]` say what
  a checkpoint is.

**Where checkpoints live:** one `.pt` per tracer bin, at

```
$SCRATCH/tracer-forecast-emulator/{analysis}/models/{release}/{cosmo_model}/{quantity}/{version}/{tracer}.pt
```

bedcosmo's `experiments/num_tracers/emulators.yaml` names the deployed set.
Compare a checkpoint only with forecasts of its own `quantity`.

## Generate training data

```bash
src/tracer_forecast_emulator/bao/generate_training_data.sh --space fourier --cosmo-model base --n-samples 10000
src/tracer_forecast_emulator/shapefit/generate_training_data.sh --quantity covar --cosmo-model base --n-samples 5000
```

Each driver runs every tracer bin (`--tracers "LRG2 QSO"` for a subset) into one
new shared version folder:

```
$SCRATCH/tracer-forecast-emulator/{analysis}/training_data/[{release}/]{cosmo_model}/{quantity}/v{N}/{tracer}_{train,test}.npz
```

The draws are a Latin hypercube over `N_tracers` (the design-budget box,
`util.ntracers_range`) and the cosmology of `--cosmo-model` (default `base`:
`Om`, `hrdrag` for bao; the five omega-basis parameters for ShapeFit). Every row is
`forecast` at that draw. `--workers` sets the process pool, and each Fourier
worker holds several GB, so size it to free memory. An interrupted run
continues with `<same flags> --version N -- --resume`. Flags are in the
analysis READMEs. `submit_generate_training_data.sh`
is the SLURM counterpart.

## Train

```bash
bash submit_train.sh --local --analysis bao --data-release dr1 --quantity fourier \
    --cosmo-model base --nn-model dr1_base_fourier --data-dir v1 --epochs 5000
python -m tracer_forecast_emulator.deploy --analysis bao --run-id <mlflow_run_id>
```

`submit_train.sh` trains one network per tracer bin: SLURM jobs where `sbatch`
exists, local processes with `--local` (`--parallel N` runs N bins at once,
`--tracers` picks a subset). Arguments it does not consume go to `train.py`.
`--data-dir` is a `v{N}` folder name, `latest`, or an absolute path, and
`--nn-model` picks a block of `{analysis}/model_config.yaml` (Key Arguments
below). Each run is logged to the analysis's MLflow store. `deploy.py` copies
a chosen run's best checkpoint into `models/` (`--mlflow-exp` deploys a whole
experiment, `--dry-run` previews). Training never deploys on its own.

## Evaluate

```bash
python -m tracer_forecast_emulator.eval --model-path <ckpt.pt> --analysis bao --tracer-bin LRG2
python -m tracer_forecast_emulator.eval --run-id <mlflow_run_id> --analysis bao --tracer-bin LRG2
```

`eval.py` scores a checkpoint against ground truth and writes diagnostic plots,
both relative and absolute error, stacked by Ω_m band. Pass `--analysis`: it
defaults to `shapefit`. `--tracer-bin` is required.

- The ground truth is `forecast`. By default eval scores the model's own
  held-out test split (`--source test-split`) and re-forecasts
  `--drift-samples` stored rows to check the generator still produces them.
  `--source live --n-samples N` scores fresh forecasts instead. bao `covar`
  and ShapeFit `mean`, which `forecast` does not compute, use
  `util.get_pipeline`'s ground truth.
- `--quantity` is resolved from the checkpoint. Leave it unset, because
  scoring against another quantity's forecasts reports the difference between
  forecasts as emulator error, and nothing raises.
- The triangle plots come colored by worst-target error (`relerr`) and pass/fail
  (`passfail`, `--triangle-color`). A `sigma_*` target fails above `--rtol`
  relative error and a `rho_*` target above `--atol` absolute error, the split
  `util.emulator_per_target_error` defines.
- `eval_vs_<input>_*.png` shows each target's true value, prediction, |error|
  and |error|/|true| against one input at a time (one figure per input, plus
  `Om` labeled as derived where it is not an input), with binned median and p90 lines on the error rows.
- `--compare RUN_ID RUN_ID [...]` (with `--labels` and `--tracer-bin`) draws
  the same figures for two to four runs at once, each in its own color, all
  scored on the first run's test split. They go to
  `plots/<analysis>_eval_compare_<tracer>/`.
- `--run-id`, `--run-dir` and `--model-path` are checked in that order, and the
  first one given wins.

To check one point by hand, `predict(ckpt, inputs)` against
`forecast(analysis, tracer, N, **cosmology)` compares key by key.

---

## Reference

### Layout

| | |
|---|---|
| `src/tracer_forecast_emulator/` | The package: `bao/`, `shapefit/`, `plotting/`, `data/`, `tracers.yaml`, `hod.yaml`, and `train.py`, `eval.py`, `deploy.py`, `util.py`, `scale_data.py` |
| `bao/` | BAO forecast, two covariance frames (Fourier and configuration space) |
| `shapefit/` | Full-shape (ShapeFit) forecast, Fourier space |
| `plotting/` | Shared figure layer, one marker scheme for both analyses |
| `data/dr1/` | Vendored DESI tables, committed; see `PROVENANCE.md` |
| `tests/` | `python -m pytest tests/`, both suites in one process |
| `autoresearch/` | Architecture-search sandbox; winners are promoted into `{bao,shapefit}/model_config.yaml` |
| `survey/` | Offline builders that regenerate the `data/dr1/` tables from DESI's catalogs and randoms |
| `scripts/` | NERSC kernel job lists and launchers |
| `notebooks/` | Exploration |
| root | `CHANGELOG.md` (what each version changed), `submit_train.sh`, `submit_generate_training_data.sh` |

Outside this table, `bao/`, `shapefit/`, `plotting/` and `data/` mean paths
under the package. Imports are package-qualified
(`tracer_forecast_emulator.bao.core`, `tracer_forecast_emulator.util`):
the two trees define same-named modules (`core`, `fourier_space`, `mcmc`, …),
and a bare `import core` resolves to whichever analysis imported first. The
shell drivers put their own checkout's `src/` first on `PYTHONPATH`.

### Data on disk

Under `$SCRATCH/tracer-forecast-emulator/{analysis}/`: `training_data/`,
`models/`, `mlruns/`, `logs/`, `thecov_kernels/` (plus `chains/` where MCMC
runs). MLflow is per analysis, so a run ID resolves in one store only. The
`{release}` path segment is bao-only, since ShapeFit is DR1-only. Each `.npz`
holds `x` `(n_samples, n_params)`, `y` `(n_samples, n_targets)`, and the string
arrays `param_names` and `target_names`. A dataset whose rows do not all carry
every target (one network for tracers with different targets) adds a boolean
`target_mask` shaped like `y`; `train.py` then fits and scores each row on its
carried targets only.

`{quantity}` names the generator that wrote the labels. For bao it is the
covariance frame:

| bao quantity | frame | covariance | written by `generate_covar_data.py` |
|---|---|---|---|
| `fourier` | P(k) multipoles, DESI's fiducial coordinates | thecov survey kernels, windowed | `--space fourier` |
| `config` | ξ(s) multipoles | Grieb 2016 Gaussian ξ-cov | `--space config` |
| `lya` | Lya_QSO: forest auto + quasar cross | per-mode Gaussian (`bao/lya.py`) | `--space lya` |

They share target names, but they are different forecasts, not a cross-check.
At the fiducial they differ by tens of percent depending on tracer and
distance (`bao/comparison_plots.py score --space frames`
measures it).

The Fourier labels of both analyses are forecast in DESI's fiducial
coordinates, the frame DESI lays its data out in: θ's spectrum is
AP-remapped in through q' = D_θ / D_fid, and the frozen thecov kernels and the
window, which are survey geometry built at the fiducial, are exact there. The
generators have no other coordinate system, and no unwindowed or
fixed-template Fourier labels.

> **`covar` means two unrelated things in bao.** As a path segment, it is the
> legacy `fourier_space.py main()`'s 2×2 covariance contract
> (`cov_DH_over_rd_DH_over_rd`, …). As an eval quantity in `util.get_pipeline`,
> it is the σ-triplet from an unwindowed Fourier forecast. Neither is a label
> set `forecast` produces. In ShapeFit, `covar` is the σ/ρ labels in DESI's
> fiducial coordinates.

### DESI inputs

The vendored tables in `data/dr1/` are committed, so a fresh checkout needs no
download to run the analysis code. `init_desi_data.py` fetches the larger
public DR1 products (anonymous HTTPS) into `~/data/desi/`. bao `config` and
the DESI-comparison and covariance-validation scripts need them, and so does
rebuilding the vendored tables:

```bash
python -m tracer_forecast_emulator.init_desi_data --dry-run   # sizes of whatever is missing
python -m tracer_forecast_emulator.init_desi_data             # lss + bao + fs + cov (not randoms)
```

### Key arguments

Both CLIs document themselves with `--help`. These are the arguments with
consequences.

| | |
|---|---|
| `--analysis` | `bao` or `shapefit`. Defaults to `shapefit` in `train.py` and `eval.py`, and must match the checkpoint at eval. |
| `--quantity` | The label set (Data on Disk). It selects both the data path and the ground-truth generator. |
| `--cosmo-model` | `base`, `base_w`, `base_w_wa`, `base_omegak`, `base_omegak_w_wa`: which cosmological parameters vary. |
| `--data-release` | `dr1` / `dr2`. Anchors the `N_tracers` box and forms a path segment. |
| `--tracer-bin` | One bin. Scopes the priors, `zrange` and `z_eff`. |
| `--nn-model` | A block of `{analysis}/model_config.yaml`. bao has no `base` or `default` block, so name one (`dr1_base_config`, `dr1_base_fourier`, …). ShapeFit's `default` (base covar) is the fallback for any `--cosmo-model`; its other blocks are `mean`, `base_w_wa_covar` and `base_w_wa_mean`. |
| `--data-dir` | `latest` (highest `v{N}`), a folder name, or an absolute path. |
| `--log-inputs` | Standardize the log of these inputs (`N_tracers` for datasets drawn over decades of N). |
| `--log-normalize` | Symlog the targets before the z-score. |
| `--select-metric` | Which checkpoint is kept. `cov` (default) uses the median physical error of the predicted σ/ρ covariance (`util.emulator_covariance_error`) and counts non-positive-definite rows. `sigma` uses the σ targets alone, `value` (where there are no σ targets, as for the ShapeFit mean) the median \|pred − true\| over the training labels' interquartile range, and `test_loss` the raw loss. `cov` falls back to `sigma`, and `sigma` to `value`; the run's `selected_on` param records which was used. |

A `model_config.yaml` block sets `architecture` (a name in
`architectures.ARCHITECTURE_REGISTRY`; `resnet`, a SiLU residual MLP, for
both), a `model:` block of that architecture's constructor arguments (`width`,
`n_blocks`, `expand`, `dropout`), and the optimizer. Training uses the first
CUDA device. Evaluation runs on the CPU unless `EMULATOR_DEVICE` (e.g.
`cuda:0`) is set.

### What a checkpoint records

`predict` applies all of this. It matters when reading a checkpoint by hand.

- `param_names`, `target_names`, `analysis`, `quantity`, `cosmo_model`, and
  for bao Fourier `coords`. Eval refuses a bao Fourier checkpoint without
  `coords`.
- `x_mu`/`x_sigma` and `log_inputs`: standardize through
  `util.standardize_emulator_inputs`. A hand-written `(x - x_mu) / x_sigma`
  feeds a log-input network linear N and returns wrong σ without raising.
- `x_train_min`/`x_train_max`: the raw training box.
- `y_mu`/`y_sigma`, `log_normalize`/`y_linthresh`, `scale_expressions`: the
  target decode (`util.decode_and_unscale`).
- `y_train_norm_min`/`y_train_norm_max`: `util.load_model` wraps the network in
  `util.OutputClamp`, keeping its normalized output within this range plus
  `OUTPUT_CLAMP_MARGIN`. A network unstable somewhere in its box would
  otherwise decode to inf there. The clamp makes such points finite, not right:
  they decode to a large σ, which a likelihood reads as "no information".
- `kind` and `output` (`util.MODEL_KINDS`, `util.MODEL_OUTPUTS`): `train.py`
  writes `network`/`absolute`. `bao/lya.py`'s Lya table is `table`/
  `ratio_to_nominal`, which rescales a reference covariance. Files without the
  keys read as absolute networks.

### `scale_data.py`

Rewrites a directory of `.npz` files with `y` multiplied by a function of the
inputs, for targets that span too many decades to standardize well:

```bash
python -m tracer_forecast_emulator.scale_data <data_dir> 'sigma_*:hrdrag'
```

An expression is infix over `+ - * / ^ **`, parentheses, `exp()`, `log()` and
the dataset's `param_names`. Prefix it with `PATTERN:` (comma-separated fnmatch
globs over target names) to scale only those targets. Output goes to
`<data_dir>_<suffix>_scaled` with a `scale_info.json`; any other per-row
arrays in the files (such as `from_cosmo_samples`) are copied unchanged.
`train.py` records the expressions as `scale_expressions`, and every consumer
divides them back out,
so a model trained on scaled data is still scored and used in physical units.
The σ floor is applied after unscaling, so it keeps its physical meaning.

**Scope an expression whenever the targets are not the same kind of
quantity.** bao's σ(D/r_d) go as 1/hrdrag, so `sigma_*:hrdrag` removes that
dependence from the labels. ρ has no hrdrag dependence, and scaling it would
inject the whole hrdrag range into the easiest target. It would also make ρ
unrepresentable, since the decode puts `rho_*` through `tanh`.
`tests/bao/test_target_scaling_roundtrip.py` covers the expression language and
the round trip.

**`--sigma-cap CAP` caps the labels of near-non-detection rows.** Per row, the
largest `sigma * sqrt(N_tracers / N_ref)` over the `sigma_*` targets is brought
down to CAP, every `sigma_*` target of the row scaled by the same factor (ρ
untouched). `N_ref` is the tracer's `--data-release` count (`util.ntracers`).
The cap is applied in physical units before the expressions:

```bash
python -m tracer_forecast_emulator.scale_data <data_dir> 'sigma_*:hrdrag' --sigma-cap 100
# -> <data_dir>_sigma_hrdrag_scaled_cap100
```

Near a non-detection σ climbs from O(0.01) to O(1e7) across small steps in
cosmology; fitting that costs accuracy everywhere, and a network that misses it
predicts a small σ, claiming information the design does not have. At CAP = 100
a capped row holds less than ~1e-4 of a typical row's information, so a σ at the
cap reads as "effectively unconstrained". `scale_info.json` records the cap
(`sigma_cap`: value, definition, release, per-tracer `n_ref`, rows capped per
file), `train.py` copies it into the checkpoint as `sigma_cap` with that
tracer's `n_ref`, and the raw data stays uncapped. `tests/test_sigma_cap.py`
covers it.
