# autoresearch (emulator)

Architecture-search sandbox (after Karpathy's `autoresearch`) for the
tracer-forecast σ-emulators. An agent searches over architectures here on its own
branch, then **promotes the winner into the production pipeline for its
analysis** — an entry in `{bao,shapefit}/model_config.yaml`, plus a class in
`architectures.py` when the winner is structurally new. `prepare.py` stays
read-only.

**Both analyses use this sandbox.** Nothing here is bao-specific: `prepare.py`
just loads `{TRACER}_{train,test}.npz`. Both analyses build their networks from
the one `architectures.py`, so the two differ only in which `model_config.yaml`
the winner's entry lands in.

Only the PROMOTION reaches `main` — the `<analysis>/model_config.yaml` entry
(plus `architectures.py` if the architecture is structurally new). The search
branch stays unmerged, as the record of how that entry was arrived at, and its
`experiments.md` never reaches `main`.

See `program.md` for the full workflow (search → promote → train → eval).

`model_config.yaml` and `architectures.py` are package files, under
`src/tracer_forecast_emulator/`.

## Files

- `model.py` — the architecture under search (`ResNetRegressor`). Single place to
  edit model *structure*; kept identical to `architectures.py` so promotion is a
  copy.
- `screen.py` — fast pre-filter (compressed schedule, cheap ranking). **Mis-ranks
  near the noise floor — prune only, never decide with it.**
- `validate.py` — AUTHORITATIVE: faithful full production schedule, seed-swept.
  `--physical` additionally reports per-target error in physical units (relative
  for `sigma_*`, absolute for `rho_*`), full-box and within `--band` (default
  per analysis, in its own inputs: bao Om, shapefit omega_cdm and h) — the
  metric program.md requires for any raw-vs-symlog comparison, since the
  standardized `test_mse` is not comparable across target spaces.
- `summarize.py` — reads a campaign's runs back out of MLflow (every production
  training run, and every `validate.py` run launched with `--mlflow-exp`) into
  the comparison table that goes in `experiments.md`, so the log cites numbers
  the code produced. `--score` recomputes physical-unit error from a deployed
  checkpoint and its own test split; `--band` picks the region at report time.
- `prepare.py` — fixed data loading, z-score standardization, `evaluate_test_mse`
  metric. **Read-only.**
- `program.md` — the search/promotion protocol.
- `experiments.md` — running log of what was tried and why. Lives on the search
  BRANCH, not on `main` (see above), so a fresh checkout of `main` will not have
  one; each campaign starts its own.
- `dev/` — gitignored scratch for `screen.py`/`validate.py` `.tsv`/`.log` outputs.

Training is **not** done here — the real model is trained by the production
`python -m tracer_forecast_emulator.train` after promotion.

## Running a search

Uses the repo's conda `emulator` env — no `uv`.

```bash
cd ~/tracer-forecast-emulator/autoresearch
PY="$HOME/miniconda3/envs/emulator/bin/python"

# EMULATOR_DATA_DIR is REQUIRED in practice: prepare.py's built-in default
# predates the current training_data layout and points at a path that no
# longer exists. Point it at the dataset the search is for (see Data below).
export EMULATOR_DATA_DIR="$SCRATCH/tracer-forecast-emulator/<analysis>/training_data/<release>/<cosmo_model>/<quantity>/v<N>"
export EMULATOR_TRACER=LRG2
# Set EMULATOR_LOG_NORMALIZE=1 to search in symlog target space (see program.md);
# whether that wins is a property of the DATA, so screen both arms.

$PY prepare.py                                   # verify data loads
CUDA_VISIBLE_DEVICES=0 $PY screen.py   --out dev/screen.tsv   width=16,n_blocks=4,expand=4 width=24,n_blocks=6,expand=4   # fast prune
CUDA_VISIBLE_DEVICES=0 $PY validate.py --out dev/validate.tsv --seeds 42 123 width=24,n_blocks=6,expand=4   # faithful, seed-swept
```

## Data

Consumes the same `{TRACER}_train.npz` / `{TRACER}_test.npz` arrays
(`x`, `y`, `param_names`, `target_names`) produced for the production
`train.py`, so any existing emulator training set works unchanged — either
analysis, any quantity. Both analyses use the same layout, differing only in
their quantities:

```
bao:      {SCRATCH}/tracer-forecast-emulator/bao/training_data/{release}/{cosmo_model}/{config|fourier|fourier_thetacoords}/{vN}
shapefit: {SCRATCH}/tracer-forecast-emulator/shapefit/training_data/{release}/{cosmo_model}/{covar|covar_thetacoords|mean}/{vN}
```

Which dataset a search should use is the current production one for that
analysis and quantity; check the dataset's date against the root `CHANGELOG.md`
Labels lines before searching on it, since an architecture chosen on stale labels is chosen for the
wrong function.
