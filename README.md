# tracer-forecast-emulator

Neural emulators for the forecast errors of a DESI-like survey. Two forecast
pipelines, anchored to DESI DR1's geometry and n(z), compute how well such a
survey constrains cosmology as a function of `(cosmology θ, N_tracers)`, and a
PyTorch stack learns that mapping so bedcosmo's `num_tracers` experiment can
evaluate it cheaply inside a likelihood. Formerly `desilike-emulator`; the
package was `desilike_emulator`, and the changelogs keep that name.

```
BAO       (θ, N) ──►  σ(D_H/r_d), σ(D_M/r_d), σ(D_V/r_d)
ShapeFit  (θ, N) ──►  σ(qiso), σ(qap), σ(f_sigmar), σ(m) + 6 ρ     [--quantity covar]
          (θ)    ──►    qiso,    qap,    f_sigmar,    m            [--quantity mean]
```

The forecast pipelines are the substance; the emulator is a fit to their
output. **`bao/README.md` and `shapefit/README.md` document the pipelines and
are authoritative for their CLIs** — this file covers the shared emulator stack
and how the pieces fit together. `AGENTS.md` is the orientation file for agents
working in the repo.

## Layout

| | |
|---|---|
| `bao/` | BAO forecast, two independent covariance frames (Fourier + config space) |
| `shapefit/` | Full-shape (ShapeFit) forecast, Fourier space |
| `plotting/` | Shared figure layer — one marker scheme, both analyses |
| `autoresearch/` | Architecture-search sandbox; winners are promoted into `{bao,shapefit}/model_config.yaml` (and `architectures.py` when structurally new) |
| `tests/` | `pytest tests/` — both suites in one process |
| `data/dr1/` | Vendored DESI tables, committed; see `PROVENANCE.md` |
| `survey/` | Offline builders that regenerate the `data/dr1/` tables from DESI's catalogues and randoms |
| `notebooks/` | Exploration — training curves, errors, the ShapeFit extractor |
| `src/tracer_forecast_emulator/` | The package: `bao/`, `shapefit/`, `plotting/`, `data/`, `tracers.yaml`, `hod.yaml`, and `train.py`, `eval.py`, `util.py`, `scale_data.py` |
| `scripts/` | NERSC kernel job lists and launchers |
| root | the submit drivers (`submit_train.sh`, `submit_generate_training_data.sh`) |

## Install

```bash
conda activate emulator
pip install -e .
```

The package is `src/tracer_forecast_emulator/` (src layout — see
`pyproject.toml`); outside the Layout table, `bao/`, `shapefit/`, `plotting/`,
`data/` and the module files in this README mean paths under it. `bao/` and
`shapefit/` import as
`tracer_forecast_emulator.bao.<module>` /
`tracer_forecast_emulator.shapefit.<module>`, and the root modules as
`tracer_forecast_emulator.util` etc. Every import in the repo uses those
qualified names and nothing edits `sys.path`, so the scripts need the editable
install (the submit drivers instead put their own checkout's `src/` first on
`PYTHONPATH`). Both trees define ten same-named modules (`core`, `mcmc`,
`fourier_space`, …), and a bare `import core` would resolve to whichever
analysis imported first.

Requires `desilike` and its dependencies. The forecast pipelines are pinned to
desilike @ `4cfd6bec` and cosmoprimo @ `1b100803` (plus `lsstypes`, and
`velocileptors` for ShapeFit) — **install from the SHAs, not bare `main`**; the
reason and the exact commands are in `bao/README.md`. Training and evaluation
also need `torch` and `mlflow`.

`SCRATCH` should be set. Everything defaults under
`$SCRATCH/bedcosmo/num_tracers/emulator/`; unset, `util._scratch_root` falls
back to `~/scratch`.

## Data on disk

Per analysis, four siblings under `emulator/{analysis}/`: `training_data/`,
`models/`, `mlruns/`, `logs/` (plus `chains/` where MCMC runs). MLflow is
per-analysis, so a run ID resolves in one store only.

```
training_data/[{data_release}/]{cosmo_model}/{quantity}/v{N}/{tracer}_{train,test}.npz
```

The `{data_release}` segment is **bao-only** — ShapeFit is DR1-only and omits
it. `{quantity}` records which generator wrote the labels: `covar` or `mean`
for ShapeFit, and for bao the `--space` value, since the generator reuses it as
the path segment. Each `.npz` holds `x` `(n_samples, n_params)`, `y`
`(n_samples, n_targets)`, and the string arrays `param_names` /
`target_names`.

### The bao segments

`--space {config,fourier}` is the **covariance frame** — the two data types the
BAO analysis works in. The path segment is that frame, and for Fourier also the
coordinates the forecast is made in (`core.FOURIER_QUANTITY`):

| segment | frame | data | covariance | written by |
|---|---|---|---|---|
| `config` | configuration space | ξ(s) multipoles | Grieb 2016 Gaussian ξ-cov | `generate_covar_data.py --space config` |
| `fourier` | Fourier space, DESI's fiducial coordinates | P(k) multipoles | thecov survey kernels, windowed | `generate_covar_data.py --space fourier` |
| `fourier_thetacoords` | Fourier space, θ's coordinates | P(k) multipoles | thecov survey kernels, windowed | `generate_covar_data.py --space fourier --coords theta` |
| `lya` | Fourier space, Lya_QSO only | forest auto + quasar cross | per-mode Gaussian (`bao/lya.py`) | `generate_covar_data.py --space lya` |

Both carry the same target contract, `core.SIGMA_TARGET_NAMES`, but they are
different forecasts, not a cross-check: at the fiducial cosmology and DR1 counts
they differ by tens of percent depending on tracer and distance (bao/CHANGELOG
§123; measure it with `bao/comparison_plots.py score --space frames`).

Windowing is **on by default** for `--space fourier`; `--no-windowed` gives the
unwindowed desilike covariance, in θ's coordinates. Both arms land in
`fourier_thetacoords/`, so an explicit `--no-windowed` run produces labels that
eval's `fourier_thetacoords` quantity will misread — it always applies the
window. That mismatch is not visible in the numbers, only in their size (#16).

> **A third name, `covar`, means two unrelated things — do not assume it is a
> frame.** As a *path segment* it belongs to the legacy `fourier_space.py`
> `main()`, whose target contract is the older 2×2 covariance
> (`cov_DH_over_rd_DH_over_rd`, …), **not** the σ-triplet. As an *eval
> quantity* in `util.get_pipeline` it means the σ-triplet from an unwindowed
> Fourier `run_fisher`. Those are different things sharing a name, and no
> `covar/` directory exists on this box. If you are choosing a frame, the
> choice is `config` or `fourier`.

### DESI inputs

The vendored tables in `data/dr1/` are the source of truth, and are committed —
a fresh checkout can generate training data and run forecasts with **no
download**. `init_desi_data.py` fetches the larger public DR1 products
(anonymous HTTPS, no NERSC account) into `~/data/desi/`, and is needed only to
*rebuild* those tables or to run the DESI-comparison and covariance-validation
scripts:

```bash
python -m tracer_forecast_emulator.init_desi_data --dry-run   # sizes of whatever is missing
python -m tracer_forecast_emulator.init_desi_data             # lss + bao + fs + cov (not randoms)
```

## Workflow

**1 — generate.** Per-analysis drivers run every tracer into one shared,
auto-incremented `v{N}`. Details and flags in the analysis READMEs.

```bash
bao/generate_training_data.sh       --space config   --cosmo-model base --n-samples 10000
bao/generate_training_data.sh       --space fourier  --cosmo-model base --n-samples 10000
shapefit/generate_training_data.sh  --quantity covar --cosmo-model base --n-samples 5000
```

On NERSC, `submit_generate_training_data.sh` is the SLURM counterpart — one job
per tracer, with the shared `v{N}` resolved once on the login node so the
parallel jobs don't each auto-increment into their own folder.

**2 — train.** `submit_train.sh` is the driver: one job (or local process) per
tracer, auto-detecting SLURM.

```bash
bash submit_train.sh --analysis bao --data-release dr1 --quantity config \
    --cosmo-model base --nn-model dr1_base_config --data-dir v2 --epochs 5000

bash submit_train.sh --local --parallel 6 --analysis bao --quantity config ...
```

`--parallel N` (local only) runs N tracers concurrently — the nets are tiny and
launch-bound, so six bins take ~12 min rather than ~50. `--gpu ID` pins the
device. Everything not consumed by the driver is forwarded to `train.py`, which
you can also call directly per tracer.

**3 — evaluate.** `eval.py` draws fresh Latin-hypercube parameters, runs the
*live* forecast pipeline as ground truth, and writes diagnostic plots.

```bash
python -m tracer_forecast_emulator.eval --run-id <mlflow_run_id> --analysis bao --tracer-bin LRG2
```

`--run-id`, `--run-dir` and `--model-path` identify the checkpoint, in that
precedence order — `--model-path` is ignored if either of the others is set.

> **`--quantity` must match the generator that wrote the labels.** It defaults
> to `None`, meaning *resolve from the checkpoint* (`train.py` records it) —
> leave it that way. `config` and `fourier` labels are both the σ-triplet, so a
> mismatch does not raise; it silently reports a large "error" that is pure
> convention mismatch, and it has happened twice.

The triangle plots come in two colourings (`--triangle-color`, both by default).
`relerr` shades each point by its worst target's error, with no threshold.
`passfail` marks each target pass or fail on its own scale, one test per family:

- a `sigma_*` target fails when its relative error |Δ|/σ exceeds `--rtol`;
- a `rho_*` target fails when its absolute error |Δ| exceeds `--atol`.

There is no combined `isclose`-style budget (|Δ| > atol + rtol·|true|): with one
atol across σ's of different sizes, that budget's strictness depended on σ. The
split is `util.emulator_per_target_error`'s, the same one the `relerr` shading
and `train.py`'s sigma score use. On the targets triangle a point is red in a panel
only if one of that panel's own two targets fails; on the inputs triangle a row
is red if any target fails.

## Using a trained emulator

A deployed checkpoint is one `.pt` per tracer bin, under
`emulator/{analysis}/models/{release}/{cosmo_model}/{quantity}/{version}/{tracer}.pt`
in `$SCRATCH/bedcosmo/num_tracers/`. `util.predict` goes from that file to
physical targets in one call:

```python
from tracer_forecast_emulator.util import predict

sig = predict("…/bao/models/dr1/base/fourier/v3_sigma_hrdrag_scaled/LRG2.pt",
              {"N_tracers": [3e5, 1e6, 3e6], "Om": 0.3, "hrdrag": 99.0})
sig["sigma_DH_over_rd"], sig["sigma_DM_over_rd"], sig["rho_DH_DM"]   # each shape (3,)
```

- **Inputs** are named by the checkpoint's `param_names`, in raw units:
  `N_tracers` an absolute tracer count, the cosmology as the forecast takes it
  (bao: `Om`, `hrdrag` = h·r_d in Mpc, plus `Ok`/`w0`/`wa` in extended models;
  ShapeFit: `omega_cdm`, `omega_b`, `h`, `ln10A_s`, `n_s`).
  Pass a dict of scalars or arrays that broadcast together, or an array whose
  last axis is `param_names` in order.
- **Outputs** are `{target_name: array}` over `target_names`, shaped like the
  inputs' broadcast shape, float64, in the forecast's own units: bao σ of
  `D_H/r_d`, `D_M/r_d` (dimensionless) and their correlation ρ; ShapeFit σ/ρ of
  its compressed parameters (`covar`) or their values (`mean`).
- Everything the checkpoint records is applied — `log_inputs`, the input and
  target standardization, `log_normalize`, `scale_expressions` (divided back
  out) — so there is nothing to decode by hand. Inputs outside the trained box
  (`x_train_min`/`x_train_max`) raise an `EmulatorExtrapolationWarning`; they
  are predicted, not clamped. Pass a loaded checkpoint dict instead of a path
  to avoid re-reading the file.

`eval.py` and `plotting/check_nz_scaling.py` go through `predict`; bedcosmo
keeps its own torch path, because its likelihood needs gradients through the
decode.

## Key arguments

Both CLIs are `--help`-documented; these are the ones with consequences.

| | |
|---|---|
| `--analysis` | `bao` or `shapefit`. Default `shapefit`; must match the checkpoint at eval. |
| `--quantity` | bao: `config` or `fourier` (the two frames, above; `covar` is legacy). ShapeFit: `covar`, `mean`. Selects both the data path and the ground-truth generator. |
| `--cosmo-model` | `base`, `base_w`, `base_w_wa`, `base_omegak`, `base_omegak_w_wa` — which cosmological parameters vary. |
| `--data-release` | `dr1` / `dr2`, bao only. Anchors the `N_tracers` box and forms a path segment; must match the data. |
| `--tracer-bin` | One bin. `BGS LRG1 LRG2 LRG3_ELG1 ELG2 QSO` for bao, `LRG3` in place of `LRG3_ELG1` for ShapeFit (ELG1 is excluded from full shape). `Lya_QSO` exists in the schema but is gated off. Scopes the priors, `zrange` and `z_eff`. |
| `--nn-model` | Hyperparameter block in `{analysis}/model_config.yaml`. |
| `--data-dir` | `latest` (highest `v{N}`), a folder name, or an absolute path. |
| `--select-metric` | `cov` (default) picks the deployed checkpoint on the median physical error of the predicted σ/ρ covariance rather than test loss (`util.emulator_covariance_error`: the eigenvalues of C_true⁻¹C_pred, as a log10 ratio), and counts rows whose predicted matrix is not positive definite. `sigma` scores the σ targets alone, in the same units. `--select-detect-cap` excludes the data-starved tail above that σ. Both are logged every epoch on both splits, whichever selects (`epoch_cov_score`, `epoch_sigma_score`, `epoch_train_*`); older runs logged the sigma score as `epoch_phys_score`. Targets that are not a σ/ρ covariance fall back to `sigma`, and targets with no σ to the test loss; the run's `selected_on` param records which was used. `phys` is an alias for `sigma`. |

**`--nn-model` is effectively required for bao.** `bao/model_config.yaml` has
neither a `base` key nor a `default` one, so the fall-through
(`--nn-model` → `--cosmo-model` → `default`) finds nothing — use
`--nn-model dr1_base_config`. `shapefit/model_config.yaml` defines a single
`default`, so any `--cosmo-model` resolves.

A YAML block sets `architecture` (a name in `architectures.ARCHITECTURE_REGISTRY`;
currently `resnet` for both analyses — a SiLU residual MLP), the shape as a
`model:` block of that architecture's own constructor arguments (for `resnet`:
`width`, `n_blocks`, `expand`, `dropout`) and the optimizer (`lr`,
`final_lr_frac`, `weight_decay`, `batch_size`, `warmup_fraction`,
`scheduler_type`, `lr_restarts`, `lr_gamma`, `grad_clip`).

Training uses the first available CUDA device. Evaluation runs on the CPU (one
forward pass over the test split, and the GPUs may be shared); set
`EMULATOR_DEVICE` (e.g. `cuda:0`) to use a GPU.

## `scale_data.py`

Rewrites a directory of `.npz` files with `y` multiplied by a function of the
inputs — used when raw targets span too many decades to standardize well.

```bash
python -m tracer_forecast_emulator.scale_data <data_dir> <expr1> [expr2 ...]
```

Each expression is infix over `+ - * / ^ **`, parentheses, `exp()`, `log()`,
and variables drawn from the dataset's own `param_names` (`N_tracers`, `Om`,
`Ok`, `w0`, `wa`, `hrdrag`). Output goes to `<data_dir>_<suffix>_scaled` with a
`scale_info.json`; `train.py` copies the expressions into the checkpoint
(`scale_expressions`, also an MLflow param) and both it and `eval.py` divide
them back out, so **a model trained on scaled data is still scored, plotted and
compared in physical units.** `tests/bao/test_target_scaling_roundtrip.py`
covers the expression language and the scale/unscale round trip.

### Scope an expression to some targets

Prefix an expression with `PATTERN:` — a comma-separated list of fnmatch globs
over target names — to leave the other targets alone. A bare expression applies
to all of them.

```bash
python -m tracer_forecast_emulator.scale_data .../fourier/v4 'sigma_*:hrdrag'
```

**Scope it whenever the targets are not the same kind of quantity.** In the bao
σ-triplet, `sigma_DH_over_rd` and `sigma_DM_over_rd` go as `1/hrdrag` to within
measurement noise, so `sigma_*:hrdrag` takes that dependence out of the labels
entirely. The dimensionless `rho_DH_DM` does not: it has no `hrdrag` dependence
and is confined to a narrow negative band. Scaling ρ as well would inject the
whole `hrdrag` prior range as spurious dependence into the one easy target —
and worse, it is unrepresentable: `transform_emulator_targets_inverse` puts
`rho_` through `tanh`, so a ρ scaled well outside ±1 could never be predicted at
all.

Unscaling happens at every boundary where scaled targets meet physical ones —
`util.decode_and_unscale` for predictions, `util.unscale_targets` for stored
labels. Two consequences worth knowing: the σ floor (`DEFAULT_SIGMA_FLOOR`) is
applied *after* unscaling, so it keeps its physical meaning rather than becoming
`1e-4/hrdrag`; and `eval.py` unscales the stored test split before the generator
drift check, which would otherwise report the scale factor as drift.

For the same problem without rewriting the data, `train.py --log-normalize`
applies a symlog transform to the targets before the z-score.

Inputs have the matching option. `train.py --log-inputs N_tracers` standardizes
log N instead of N, for datasets drawn with `generate_covar_data.py
--ntracers-dist loguniform` over several decades of N. Under a linear input the
low-N decades, where σ changes fastest, would be squeezed into a sliver of the
standardized range. The checkpoint records the list as `log_inputs`, and it
records the raw training box as `x_train_min`/`x_train_max`. Anything that feeds
a checkpoint raw inputs goes through `util.standardize_emulator_inputs`, which
applies both transforms; a hand-written `(x - x_mu) / x_sigma` gives a
log-input net linear N and returns wrong σ without raising.

Outputs are bounded the same way. The checkpoint records the normalized training
labels' range as `y_train_norm_min`/`y_train_norm_max`, and `util.load_model`
returns the network wrapped in `util.OutputClamp`, which keeps its normalized
output within that range plus `OUTPUT_CLAMP_MARGIN` (25% of the range on each
side). A network can be unstable somewhere in its input box, usually far from
the tempered prior where the 20% uniform rows are sparse; there the exponential
label decode turns its raw output into inf or a 1e15-scale σ. The clamp keeps
those points finite. It does not make them right: they decode to a large σ,
which a likelihood reads as "this tracer carries no information". Checkpoints
without the range load unclamped.

Every model file also declares `kind` and `output`: what it is and how a
consumer applies its outputs (`util.MODEL_KINDS`, `util.MODEL_OUTPUTS`).
`train.py` writes `kind="network"`, `output="absolute"`. `bao/lya.py`'s Lya table
is `kind="table"`, `output="ratio_to_nominal"`, rescaling a reference covariance.
Checkpoints from before the keys existed read as absolute networks
(`util.checkpoint_output`).
