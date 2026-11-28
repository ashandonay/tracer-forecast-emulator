# autoresearch — tracer forecast emulator

Have the LLM search for the best NN architecture for a given emulator **config**
(BAO/shapefit σ-emulators), on its own git branch, then **promote the winning
architecture into the production pipeline for that analysis** (`bao/` or
`shapefit/`). Nothing in this sandbox is bao-specific -- `prepare.py` just loads
`{TRACER}_{train,test}.npz`.

The sandbox in `autoresearch/` is yours to edit freely during a search. The
durable output is the change to `<analysis>/model_config.yaml` (and to the shared
`architectures.py` if a new architecture class is added). ONLY that promotion goes to
`main`; the search branch and its `experiments.md` stay where they are, as the
record of how the entry was arrived at.

Paths below like `bao/`, `shapefit/` and `architectures.py` are package paths,
under `src/tracer_forecast_emulator/`.

## Runtime

Conda `emulator` env (torch + CUDA); no `uv`. Use only packages in that env.

```bash
cd ~/tracer-forecast-emulator/autoresearch
PY="$HOME/miniconda3/envs/emulator/bin/python"
# EMULATOR_DATA_DIR is required: prepare.py's built-in default predates the
# current training_data layout and no longer resolves.
export EMULATOR_DATA_DIR=$SCRATCH/tracer-forecast-emulator/<analysis>/training_data/<release>/<cosmo_model>/<quantity>/v<N>
export EMULATOR_TRACER=LRG2
$PY prepare.py    # verify the data loads + print stats
```

## The sandbox (edit freely during a search)

- **`model.py`** — the architecture under search (`ResNetRegressor`). This is the
  single place to change model *structure*. Kept identical in class name/signature
  to `architectures.py` so promotion is a clean copy.
- **`screen.py`** — fast pre-filter: trains each config (e.g. `width=24,n_blocks=6,expand=4`) on a
  short compressed schedule, ranks cheaply, selecting on the same metric as
  `validate.py`. **Caveat: it mis-ranks** when the metric has a late LR-restart
  deep minimum — use it only to prune obviously-bad capacity, never for the final
  call.
- **`validate.py`** — the best SCREEN available here, not an oracle: faithful full
  production schedule (mirrors `train.py`: `scheduler_type=lambda`, warm restarts,
  with lr / restarts / gamma / weight decay / batch / warmup read from the
  analysis's `model_config.yaml` block, `--nn-model`, default `default` where one
  exists), seed-swept, selecting on `--select-metric` (default
  **cov**, the metric `train.py` deploys on). `--analysis` is inferred from the
  data path. Reliable for excluding
  undercapacity. **NOT reliable for fine ranking between nearby capacities** —
  see *What a ladder can and cannot decide* below. No promotion rests on it alone.
- **`summarize.py`** — reads a campaign's runs back out of MLflow into the table
  that goes in `experiments.md`; `--score` recomputes physical-unit error for a
  deployed checkpoint. Cite its output rather than retyping numbers.
- **`prepare.py`** — READ-ONLY metric/loader (z-score + `evaluate_test_mse`). One
  opt-in knob: `EMULATOR_LOG_NORMALIZE=1` applies the SAME symlog transform as
  production `train.py --log-normalize` before the z-score. **Required** for configs
  whose raw targets span many decades (e.g. `base_omegak_w_wa`, over degenerate
  w0/wa/Ok cosmologies) — without it a handful of samples dominate the
  standardized MSE and no architecture trains. Default OFF (raw-σ, base
  behavior). Otherwise do not modify.
- **`dev/`** — gitignored scratch for `screen.py`/`validate.py` `.tsv`/`.log` outputs.

Width/depth/expand sweeps need no code edits — pass `key=value` tokens such as
`width=24,n_blocks=6,expand=4`, and seeds via `--seeds`. The tokens are the
constructor kwargs of the class `--arch` names (default `ResNetRegressor`), so a
new class, or a new kwarg on this one, needs no edit to either driver.
For a *structural* change (new block type, normalization, etc.), edit `model.py`.

## Workflow

1. **Branch**: name it after the config being searched — for bao
   `autoresearch/<release>-<cosmo_model>-<quantity>`, for shapefit
   `autoresearch/shapefit-<quantity>` (shapefit has no release/cosmo_model
   split). One search/promotion covers all tracers.
2. **Point at the data**: set `EMULATOR_DATA_DIR` / `EMULATOR_TRACER` for the
   target config's `{TRACER}_{train,test}.npz`. Use the current production
   dataset for that config, and check its date against the root
   `CHANGELOG.md` Labels lines first.
3. **Search** (log reasoning + results to `experiments.md` as you go):
   - prune with `screen.py` (fast), then confirm with `validate.py` (faithful,
     ≥3 seeds). Edit `model.py` for structural ideas.
   - Apply the simplicity criterion: prefer the smallest model at the noise floor.
4. **Promote the winner** (see next section) — indexed by config.
5. **Train for real** with the production `train.py`. It writes nothing to
   `models/` -- every run's best model lands in its own
   `artifacts/checkpoints/model_best.pt`, which is what `summarize.py` and
   `deploy.py` read. So confirmation runs (rule 3 below) cost nothing but GPU time
   and cannot disturb a deployed model.
6. **Deploy**, separately and deliberately:
   `python -m tracer_forecast_emulator.deploy --mlflow-exp <experiment>` resolves
   one run per tracer and writes `models/`, stamping the source run id and
   experiment into each file. Training never deploys, so experiments cannot
   overwrite each other's deployed models.
7. **Evaluate** with `eval.py` on that checkpoint, against the quantity the data
   was GENERATED with -- for bao that is `config` (config-space ξ), `fourier`
   (windowed thecov in DESI's fiducial coordinates), `fourier_thetacoords` (the
   same in θ's coordinates) or `covar` (desilike's UNWINDOWED Fourier). Picking the
   wrong one does not raise; it scores against a different observable. `eval.py`
   resolves it from the checkpoint, which `train.py` records from `--quantity`.
8. **Promote only**: land the `<analysis>/model_config.yaml` entry on `main`. Do
   NOT merge the search branch -- see the note at the top.

## Promotion (the point of the whole exercise)

A promotion lands in at most two places: the searched analysis's own
`<analysis>/model_config.yaml` (always), and the shared `architectures.py` at the
package root (only for a structurally new class):

- **Hyperparameters** (a `model:` block of `width`/`n_blocks`/`expand`/`dropout`, + LR schedule)
  → **always** add/update an `<analysis>/model_config.yaml` entry. bao keys these
  `<release>_<cosmo_model>_<quantity>` (e.g. `dr1_base_config`, `dr1_base_fourier`);
  shapefit has no such split: its `default` block (the covar emulator) is what
  `train.py` falls back to for every `--cosmo-model`, and the mean emulator has
  its own `mean` block, selected with `--nn-model mean`. Include
  `architecture: <name>` (default `resnet`).
- **Target transform** → if the search used `EMULATOR_LOG_NORMALIZE=1`, set
  **`log_normalize: true`** in the same YAML entry. `train.py` honors it as a default
  (so the symlog can't be forgotten); `eval.py` inverts it automatically from the
  checkpoint metadata.
- **The architecture class** → **only if structurally new**: copy the winning
  `model.py` class into `architectures.py` (one file, shared by both analyses),
  give it a name in that file's `ARCHITECTURE_REGISTRY["<analysis>"]`, and point
  the YAML entry's `architecture:` at it. For a plain width/depth/expand winner,
  `architectures.py` does NOT change — only the YAML entry. The sweep's config
  tokens are the class's kwargs under their own names, so they go into the YAML
  `model:` block verbatim.

Promotion is a **deliberate, documented edit you make** — never have `validate.py`
auto-edit a `model_config.yaml` or `architectures.py`.

## Train + eval the promoted model (production path)

```bash
cd ~/tracer-forecast-emulator
PY="$HOME/miniconda3/envs/emulator/bin/python"
export SCRATCH=$HOME/scratch
export LD_LIBRARY_PATH=$HOME/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH

# bao. Uses architectures.py + the model_config.yaml key; saves model_best.pt
# under the MLflow run artifacts, then auto-runs eval. --nn-model names the YAML
# entry (bao has no `default` block).
# Add --parallel N to submit_train.sh --local to do all six tracers at once.
# Nothing here writes to models/; deploy when you have chosen a run.
$PY -m tracer_forecast_emulator.train --analysis bao --data-release <release> \
    --cosmo-model <cosmo_model> --quantity <quantity> --data-dir v<N> \
    --tracer-bin LRG2 --nn-model <release>_<cosmo_model>_<quantity> --epochs 10000

# Deploy the runs you chose (one per tracer) to models/, where bedcosmo looks.
$PY -m tracer_forecast_emulator.deploy --mlflow-exp <experiment> --dry-run   # inspect first
$PY -m tracer_forecast_emulator.deploy --mlflow-exp <experiment>

# shapefit. --data-release is required (the data live under
# training_data/<release>/<cosmo_model>/); --nn-model falls back to `default`
# (the covar config), so the mean emulator names its own block.
$PY -m tracer_forecast_emulator.train --analysis shapefit --quantity covar \
    --data-release <release> --data-dir v<N> --tracer-bin LRG2 --epochs 10000
$PY -m tracer_forecast_emulator.train --analysis shapefit --quantity mean \
    --data-release <release> --data-dir v<N> --tracer-bin LRG2 --nn-model mean --epochs 10000

# Eval standalone on a saved checkpoint. Leave --quantity out: eval takes it from
# the checkpoint, which records the quantity the DATA was generated with.
$PY -m tracer_forecast_emulator.eval --run-id <mlflow_run_id> --analysis bao \
    --tracer-bin LRG2 --save-path <out>
```

`train.py` standardizes identically to `prepare.py` and saves the scaler +
arch metadata into the checkpoint; `eval.py` rebuilds the model from that
metadata via `build_model` and scores it against the live σ generator for that
analysis and quantity (`bao/config_space.XiSigmaGenerator` for bao `config`,
`bao/fourier_space.run_fisher` for the Fourier quantities, and the shapefit
equivalents under `shapefit/`).

## The goal & search guidance

- **Minimize the selection metric** (`--select-metric`, default `cov` — the one
  `train.py` deploys on), then apply the **simplicity criterion**: smallest
  architecture at the noise floor wins. "At the noise floor" means indistinguishable
  across >=3 seeds, not merely close on one.
- Bracket the knee on BOTH sides. If the smallest config tried wins, the ladder
  has not found a knee -- extend it downward until error rises again.
- `evaluate_test_mse` is measured in whatever target space is active, so the
  raw and `EMULATOR_LOG_NORMALIZE=1` arms are NOT comparable to each other on
  it. Decide between arms on per-sample RELATIVE error in physical units —
  `validate.py --physical` reports exactly that (relative for `sigma_*`,
  absolute for `rho_*`, via `util.emulator_error_summary`), full-box and
  restricted to a band in the analysis's own inputs (`--band PARAM:LO,HI`,
  repeatable; default `util.DEFAULT_BANDS`, bedcosmo's plot ranges in each
  analysis's sampled inputs -- not a derived Om).
- Short screens rank capacity-to-floor but can miss a late deep minimum from the LR
  warm restarts. Where that minimum falls is a property of the DATA *and* of the
  selection metric. Seed-sweep before recording a winner, and read the best epochs
  off the sweep rather than assuming.

## What a ladder can and cannot decide

Three rules. Breaking any one of them has produced a wrong promotion before:

1. **Selection metric must match deployment.** `--select-metric` defaults to
   `cov`, the metric `train.py` deploys on. Standardized `test_mse` can disagree
   with it about which epoch, which architecture and which direction is better:
   on tail-heavy data a few rows at the prior edge dominate the standardized
   variance, so `test_mse` bottoms out early while physical bulk error keeps
   falling. `--select-metric test_mse` exists only to reproduce tables selected
   that way, whose ordering cannot be trusted.
2. **Differences inside the seed scatter are not results.** Seed scatter is
   large (tens of percent for BAO), so a one-seed gap of that size is noise and
   an apparently clean ordering on one seed can be a tie on three. Use >=3
   seeds, and report mean +- spread, before any claim of a knee.
3. **Confirm with production before promoting.** Run `train.py` on the candidate
   AND at least one neighbour, then score both with the same physical statistic.
   The loop has no other feedback path: without this step a mis-ranking harness
   never contradicts itself.

Further traps:

- **Never separate architectures on full-box `max`.** For BAO that statistic lives
  entirely at the unphysical low-Om prior edge (omega_cdm < 0 below Om ~ 0.0507) and
  is one unlucky row; it can invert the true band ordering. Use band statistics.
- **Schedule length is a search dimension this ladder does not cover.**
  `prepare.TOTAL_EPOCHS` is a constant, so a knee is always measured at a fixed
  truncated schedule — which confounds capacity with convergence RATE, and larger
  nets converge slower. Test convergence by DOUBLING `--epochs` for the top
  candidates (>=3 seeds): a schedule has plateaued when the gain from the last
  doubling is inside the seed scatter. Two things this is easy to get wrong:
  - `--epochs` STRETCHES the whole schedule (warmup and every restart cycle), so
    a doubled run is a slower schedule, not the same run continued.
  - "The best epoch is at the end of the schedule" does NOT mean unconverged.
    With a fast restart decay (e.g. gamma 0.5, where cycle 10's peak LR is 2e-3
    of cycle 1's) the best epoch lands at the end of EVERY run, converged or
    not. Only the doubling test decides.
  Stopping short of the plateau is a legitimate choice, but it is a choice, not
  convergence -- so compare candidates at the SAME schedule, and say which one.
- **Mean (value) targets have no `cov` or `sigma` metric.** Both are defined over
  `sigma_*` only. All three drivers fall back to `value` -- the mean over targets
  of the median |pred - true| / IQR(train) -- and say so (`train.py` records it as
  the `selected_on` param). The test MSE is no fallback: a few extreme-label rows
  can pin it for a whole run, and selecting on it kept an early checkpoint.

## Logging — `experiments.md`

Append a short entry per experiment (what you tried, why, and the result). Keep
the running tables of `validate.py` seed sweeps and the final promotion decision.

**`experiments.md` never reaches `main` by design** (only the promotion does), so
a lesson about the HARNESS written only there is lost at the end of the campaign.
If a campaign finds something that would mislead the next one, fix it in
`autoresearch/` (this file, `validate.py`) and land that as its own PR — separate
from the search branch, which still does not get merged.

## What you CANNOT do

- Modify `prepare.py` or its `evaluate_test_mse` metric (read-only).
- Install new packages — use only the conda `emulator` env.
- Auto-mutate `bao/` or `shapefit/` from a script — promotion is a reviewed,
  hand-made edit.
