# autoresearch — desilike emulator

Have the LLM search for the best NN architecture for a given emulator **config**
(BAO/shapefit σ-emulators), on its own git branch, then **promote the winning
architecture into the production pipeline for that analysis** (`bao/` or
`shapefit/`). Nothing in this sandbox is bao-specific -- `prepare.py` just loads
`{TRACER}_{train,test}.npz` -- and shapefit's current production architecture
was found here too (see the docstring on `shapefit/model.py`).

The sandbox in `autoresearch/` is yours to edit freely during a search. The
durable output is the change to `<analysis>/model.py` / `<analysis>/model_config.yaml`
(and `util.py` if a new architecture class is added). ONLY that promotion goes to
`main`; the search branch and its `experiments.md` stay where they are, as the
record of how the entry was arrived at.

## Runtime

Conda `emulator` env (torch + CUDA); no `uv`. Use only packages in that env.

```bash
cd ~/desilike-emulator/autoresearch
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
  to `bao/model.py` so promotion is a clean copy.
- **`screen.py`** — fast pre-filter: trains each `dim,blocks,expand` config on a
  short compressed schedule, ranks cheaply. **Caveat: it mis-ranks** when the
  metric has a late LR-restart deep minimum (see `experiments.md`) — use it only
  to prune obviously-bad capacity, never for the final call.
- **`validate.py`** — AUTHORITATIVE: faithful full production schedule (mirrors
  `train.py`: 10000 epochs, `scheduler_type=lambda`, 10 restarts, gamma 0.85),
  seed-swept. All decisions rest on this.
- **`prepare.py`** — READ-ONLY metric/loader (z-score + `evaluate_test_mse`). One
  opt-in knob: `EMULATOR_LOG_NORMALIZE=1` applies the SAME symlog transform as
  production `train.py --log-normalize` before the z-score. **Required** for configs
  whose raw targets span many decades (e.g. `base_omegak_w_wa`: σ ranges ~10 orders
  over degenerate w0/wa/Ok cosmologies) — without it the standardized MSE is
  outlier-dominated (top 0.1% of samples = 99.95% of variance) and no architecture
  trains. Default OFF (raw-σ, base behavior). Otherwise do not modify.
- **`dev/`** — gitignored scratch for `screen.py`/`validate.py` `.tsv`/`.log` outputs.

Width/depth/expand sweeps need no code edits — pass `dim,blocks,expand` tokens.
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
5. **Train for real** with the production `train.py` (saves a real checkpoint).
   Note `train.py` writes its DEPLOY checkpoint unconditionally, so a short
   experimental run silently overwrites the production model for that tracer.
   Point experiments at a throwaway `--data-dir`.
6. **Evaluate** with `eval.py` on that checkpoint, against the quantity the data
   was GENERATED with -- for bao that is `config` (config-space xi), `fourier`
   (windowed thecov, what `--space fourier --windowed` writes) or `covar`
   (desilike's UNWINDOWED Fourier). Picking the wrong one does not raise; it
   scores against a different observable. `eval.py` resolves it from the
   checkpoint, which `train.py` records from `--quantity`.
7. **Promote only**: land the `bao/model_config.yaml` entry on `main`. Do NOT
   merge the search branch -- see the note at the top.

## Promotion (the point of the whole exercise)

The architecture lives in **two** places, in the tree of the analysis you
searched (`bao/` or `shapefit/`):

- **Hyperparameters** (`hidden_dim`/`n_hidden`/`expand`/`dropout` + LR schedule)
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
  `model.py` definition into `<analysis>/model.py` as a new class, register it in
  `util.py:ARCHITECTURE_REGISTRY["<analysis>"]` under a name, and point the YAML
  entry's `architecture:` at it. For a plain width/depth/expand winner,
  `<analysis>/model.py` does NOT change — only the YAML entry.
  NB the sandbox class is `ResNetRegressor`, matching `bao/model.py` byte for
  byte; shapefit's equivalent is named `base_regressor` and is otherwise the same
  net, so a structural promotion to shapefit is a copy **plus that rename**.

Promotion is a **deliberate, documented edit you make** — never have `validate.py`
auto-overwrite `bao/` or `shapefit/` source.

## Train + eval the promoted model (production path)

```bash
cd ~/desilike-emulator
PY="$HOME/miniconda3/envs/emulator/bin/python"
export SCRATCH=$HOME/scratch
export LD_LIBRARY_PATH=$HOME/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH

# bao. Uses <analysis>/model.py + the model_config.yaml key; saves model_best.pt
# under the MLflow run artifacts, then auto-runs eval.
# Add --parallel N to submit_train.sh --local to do all six tracers at once.
$PY train.py --analysis bao --data-release dr1 --cosmo-model base --quantity config \
    --data-dir v2 --tracer-bin LRG2 --nn-model dr1_base_config --epochs 10000

# shapefit. No --data-release / --cosmo-model split, and --nn-model falls back
# to the `default` block, so the same loop is a shorter command line.
$PY train.py --analysis shapefit --quantity covar --data-dir v3 \
    --tracer-bin LRG2 --epochs 10000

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

- **Minimize the standardized test MSE** (`evaluate_test_mse`), then apply the
  **simplicity criterion**: smallest architecture at the noise floor wins.
- Bracket the knee on BOTH sides. If the smallest config tried wins, the ladder
  has not found a knee -- extend it downward until error rises again.
- `evaluate_test_mse` is measured in whatever target space is active, so the
  raw and `EMULATOR_LOG_NORMALIZE=1` arms are NOT comparable to each other on
  it. Decide between arms on per-sample RELATIVE error in physical units —
  `validate.py --physical` reports exactly that (relative for `sigma_*`,
  absolute for `rho_*`, via `util.emulator_error_summary`), full-box and
  restricted to `--om-band` (default the DESI-relevant 0.25–0.45). Before that
  flag existed the sandbox could not compute this at all and the decision had to
  be outsourced to full production A/B runs.
- **Trust only `validate.py`** for decisions. Short screens rank capacity-to-floor
  but can miss a late deep minimum from the LR warm restarts. Where that minimum
  falls is a property of the DATA, not of the schedule: the config-space campaign
  peaked around epoch 9000, the windowed-Fourier one at 500-4000. Seed-sweep
  before recording a winner, and read the best epochs off the sweep rather than
  assuming either.

## Logging — `experiments.md`

Append a short entry per experiment (what you tried, why, and the result). Keep
the running tables of `validate.py` seed sweeps and the final promotion decision.

## What you CANNOT do

- Modify `prepare.py` or its `evaluate_test_mse` metric (read-only).
- Install new packages — use only the conda `emulator` env.
- Auto-mutate `bao/` from a script — promotion is a reviewed, hand-made edit.
