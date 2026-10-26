# autoresearch — tracer forecast emulator

Have the LLM search for the best NN architecture for a given emulator **config**
(BAO/shapefit σ-emulators), on its own git branch, then **promote the winning
architecture into the production pipeline for that analysis** (`bao/` or
`shapefit/`). Nothing in this sandbox is bao-specific -- `prepare.py` just loads
`{TRACER}_{train,test}.npz` -- and shapefit's current production architecture
was found here too.

The sandbox in `autoresearch/` is yours to edit freely during a search. The
durable output is the change to `<analysis>/model_config.yaml` (and to the shared
`architectures.py` if a new architecture class is added). ONLY that promotion goes to
`main`; the search branch and its `experiments.md` stay where they are, as the
record of how the entry was arrived at.

## Runtime

Conda `emulator` env (torch + CUDA); no `uv`. Use only packages in that env.

```bash
cd ~/tracer-forecast-emulator/autoresearch
PY="$HOME/miniconda3/envs/emulator/bin/python"
# EMULATOR_DATA_DIR is required: prepare.py's built-in default predates the
# {data_release}/{cosmo_model}/{space}/{version} layout and no longer resolves.
export EMULATOR_DATA_DIR=$HOME/scratch/bedcosmo/num_tracers/emulator/bao/training_data/dr1/base/config/v2
export EMULATOR_TRACER=LRG2
$PY prepare.py    # verify the data loads + print stats
```

## The sandbox (edit freely during a search)

- **`model.py`** — the architecture under search (`ResNetRegressor`). This is the
  single place to change model *structure*. Kept identical in class name/signature
  to `architectures.py` so promotion is a clean copy.
- **`screen.py`** — fast pre-filter: trains each config (e.g. `width=24,n_blocks=6,expand=4`) on a
  short compressed schedule, ranks cheaply, selecting on the same metric as `validate.py`. **Caveat: it mis-ranks** when the
  metric has a late LR-restart deep minimum (see `experiments.md`) — use it only
  to prune obviously-bad capacity, never for the final call.
- **`validate.py`** — the best SCREEN available here, not an oracle: faithful full
  production schedule (mirrors `train.py`: `scheduler_type=lambda`, warm restarts,
  with lr / restarts / gamma / weight decay / batch / warmup read from the
  analysis's `model_config.yaml` block, `--nn-model`, default `default` where one
  exists), seed-swept, selecting on `--select-metric` (default
  **sigma**, the metric `train.py` deploys on; called `phys` until 2026-10-26). `--analysis` is inferred from the
  data path. Reliable for excluding
  undercapacity. **NOT reliable for fine ranking between nearby capacities** —
  see *What a ladder can and cannot decide* below. No promotion rests on it alone.
- **`prepare.py`** — READ-ONLY metric/loader (z-score + `evaluate_test_mse`). One
  opt-in knob: `EMULATOR_LOG_NORMALIZE=1` applies the SAME symlog transform as
  production `train.py --log-normalize` before the z-score. **Required** for configs
  whose raw targets span many decades (e.g. `base_omegak_w_wa`: σ ranges ~10 orders
  over degenerate w0/wa/Ok cosmologies) — without it the standardized MSE is
  outlier-dominated (top 0.1% of samples = 99.95% of variance) and no architecture
  trains. Default OFF (raw-σ, base behavior). Otherwise do not modify.
- **`dev/`** — gitignored scratch for `screen.py`/`validate.py` `.tsv`/`.log` outputs.

Width/depth/expand sweeps need no code edits — pass `key=value` tokens such as
`width=24,n_blocks=6,expand=4`, and seeds via `--seeds`. The tokens are the
constructor kwargs of the class `--arch` names (default `ResNetRegressor`), so a
new class, or a new kwarg on this one, needs no edit to either driver.
For a *structural* change (new block type, normalization, etc.), edit `model.py`.

## Workflow

1. **Branch**: name it after the config being searched — for bao
   `autoresearch/<release>-<cosmo_model>-<space>` (e.g.
   `autoresearch/dr1-base-config`), for shapefit `autoresearch/shapefit-<quantity>`
   (shapefit has no release/cosmo_model split). One search/promotion covers all
   tracers.
2. **Point at the data**: set `EMULATOR_DATA_DIR` / `EMULATOR_TRACER` for the
   target config's `{TRACER}_{train,test}.npz`.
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
6. **Deploy**, separately and deliberately: `python deploy.py --mlflow-exp <experiment>`
   resolves one run per tracer and writes `models/`, stamping the source run id and
   experiment into each file. Until 2026-09-17 `train.py` deployed on EVERY run, with
   the path derived from `--data-dir` alone -- so experiments overwrote each other,
   the workaround was a throwaway dataset copy per run, and one campaign left 41
   dataset copies and 60 stray deploy dirs against 2 real ones.
7. **Evaluate** with `eval.py` on that checkpoint, against the quantity the data
   was GENERATED with -- for bao that is `config` (config-space xi), `fourier`
   (windowed thecov, what `--space fourier --windowed` writes) or `covar`
   (desilike's UNWINDOWED Fourier). Picking the wrong one does not raise; it
   scores against a different observable. `eval.py` resolves it from the
   checkpoint, which `train.py` records from `--quantity`.
8. **Promote only**: land the `bao/model_config.yaml` entry on `main`. Do NOT
   merge the search branch -- see the note at the top.

## Promotion (the point of the whole exercise)

A promotion lands in at most two places: the searched analysis's own
`<analysis>/model_config.yaml` (always), and the shared `architectures.py` at the
repo root (only for a structurally new class):

- **Hyperparameters** (a `model:` block of `width`/`n_blocks`/`expand`/`dropout`, + LR schedule)
  → **always** add/update an `<analysis>/model_config.yaml` entry. bao keys these
  `<release>_<cosmo_model>_<space>` (e.g. `dr1_base_config`, `dr1_base_fourier`);
  shapefit has no such split and uses a single `default` block that `train.py`
  falls back to for every `--cosmo-model`. Include `architecture: <name>`
  (default `resnet`).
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
# under the MLflow run artifacts, then auto-runs eval.
# Add --parallel N to submit_train.sh --local to do all six tracers at once.
# Nothing here writes to models/; run deploy.py when you have chosen a run.
$PY train.py --analysis bao --data-release dr1 --cosmo-model base --quantity config \
    --data-dir v2 --tracer-bin LRG2 --nn-model dr1_base_config --epochs 10000

# Deploy the runs you chose (one per tracer) to models/, where bedcosmo looks.
$PY deploy.py --mlflow-exp bao_base_config_v6_hrdrag_scaled --dry-run   # inspect first
$PY deploy.py --mlflow-exp bao_base_config_v6_hrdrag_scaled

# shapefit. --data-release dr1 is required (the data live under
# training_data/dr1/base/); --nn-model falls back to `default` (the covar
# config), so the mean emulator names its own block.
$PY train.py --analysis shapefit --quantity covar --data-release dr1 --data-dir v4 \
    --tracer-bin LRG2 --epochs 10000
$PY train.py --analysis shapefit --quantity mean --data-release dr1 --data-dir v4 \
    --tracer-bin LRG2 --nn-model mean --epochs 10000

# Eval standalone on a saved checkpoint. --quantity must be the one the DATA was
# generated with; omit it and eval.py takes it from the checkpoint, which is
# usually what you want.
$PY eval.py --model-path <run>/artifacts/checkpoints/model_best.pt \
    --analysis bao --quantity config --tracer-bin LRG2 --save-path <out>
```

`train.py` standardizes identically to `prepare.py` and saves the scaler +
arch metadata into the checkpoint; `eval.py` rebuilds the model from that
metadata via `build_model` and scores it against the live σ generator for that
analysis and quantity (`bao/config_space.XiSigmaGenerator` for bao `config`,
`bao/fourier_space.run_fisher` windowed or not for `fourier`/`covar`, and the
shapefit equivalents under `shapefit/`).

## The goal & search guidance

- **Minimize the selection metric** (`--select-metric`, default `sigma` — the one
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
  repeatable; default `util.DEFAULT_BANDS`: bao Om 0.25–0.45, shapefit
  omega_cdm 0.1–0.2 and h 0.6–0.8, bedcosmo's plot ranges -- not a derived Om). Before that
  flag existed the sandbox could not compute this at all and the decision had to
  be outsourced to full production A/B runs.
- Short screens rank capacity-to-floor but can miss a late deep minimum from the LR
  warm restarts. Where that minimum falls is a property of the DATA *and* of the
  selection metric. Seed-sweep before recording a winner, and read the best epochs
  off the sweep rather than assuming.

## What a ladder can and cannot decide

Added 2026-09-16 after this harness ranked the best windowed-Fourier architecture
as its WORST and a net 3-6x weaker was promoted on the strength of it. Three rules,
each bought with a wrong promotion:

1. **Selection metric must match deployment.** `validate.py` used to select on
   standardized `test_mse` while `train.py` deploys on `phys`. On tail-heavy data
   these disagree about which epoch, which architecture and which direction: the
   Fourier `test_mse` bottoms out near epoch 1000 (the low-Om non-detection tail
   dominates the standardized variance) while physical bulk error keeps falling to
   ~9966. `--select-metric` now defaults to `phys` (renamed `sigma` on 2026-10-26, when the
   covariance score `cov` joined it). **Every table produced before
   this date was selected on `test_mse` and its ORDERING cannot be trusted** —
   `--select-metric test_mse` reproduces them, and is for that purpose only.
2. **Differences inside the seed scatter are not results.** BAO seed scatter is
   10-30%. A one-seed gap of that size is noise: config 24/32/48 looked like a
   clean ordering on one seed and was a three-way tie on three. Use >=3 seeds, and
   report mean +- spread, before any claim of a knee.
3. **Confirm with production before promoting.** Run `train.py` on the candidate
   AND at least one neighbour, then score both with the same physical statistic.
   The loop has no other feedback path: without this step a mis-ranking harness
   never contradicts itself, which is how the Fourier entry stayed wrong across two
   dataset generations.

Two further traps found the same day:

- **Never separate architectures on full-box `max`.** For BAO that statistic lives
  entirely at the unphysical low-Om prior edge (omega_cdm < 0 below Om ~ 0.0507) and
  is one unlucky row. It inverted the true band ordering. Use band statistics.
- **Schedule length is a search dimension this ladder does not cover.**
  `prepare.TOTAL_EPOCHS` is a constant, so a knee is always measured at a fixed
  truncated schedule — which confounds capacity with convergence RATE, and larger
  nets converge slower. Test convergence by DOUBLING `--epochs` for the top
  candidates (>=3 seeds): a schedule has plateaued when the gain from the last
  doubling is inside the seed scatter. Two things this is easy to get wrong:
  - `--epochs` STRETCHES the whole schedule (warmup and every restart cycle), so
    a doubled run is a slower schedule, not the same run continued.
  - "The best epoch is at the end of the schedule" does NOT mean unconverged.
    With a fast restart decay (shapefit's gamma 0.5, cycle 10's peak LR is 2e-3
    of cycle 1's) the best epoch lands at the end of EVERY run, converged or
    not. Only the doubling test decides.
  On shapefit v4 neither emulator plateaued by 40k epochs (every doubling cut
  error 40-45%, ~10x the seed scatter). Settling on 10k there was a deliberate
  choice, not convergence -- so compare candidates at the SAME schedule, and say
  which one.
- **Mean (value) targets have no `sigma` metric.** It is defined over `sigma_*`
  only. `validate.py`/`screen.py` fall back to test_mse and say so; `train.py`
  falls back silently and still prints it as a "sigma score". In 1 of 51 shapefit
  mean runs that selected a checkpoint 3.4x worse than the run's end -- check a
  mean run's selected epoch against its last.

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
- Auto-mutate `bao/` from a script — promotion is a reviewed, hand-made edit.
