# autoresearch (emulator)

Architecture-search sandbox (after Karpathy's `autoresearch`) for the desilike
NN σ-emulators. An agent searches over architectures here on its own branch, then
**promotes the winner into the production pipeline for its analysis** —
an entry in `{bao,shapefit}/model_config.yaml`, plus a class in
`architectures.py` when the winner is structurally new. `prepare.py`
stays read-only.

**Both analyses use this sandbox.** Nothing here is bao-specific: `prepare.py`
just loads `{TRACER}_{train,test}.npz`, and shapefit's production architecture
was itself found this way. Both analyses build their networks from the one
`architectures.py`, so the two differ only in which `model_config.yaml` the
winner's entry lands in.

Only the PROMOTION reaches `main` — the `<analysis>/model_config.yaml` entry
(plus `architectures.py` if the architecture is structurally new). The search
branch itself stays put as the record of how that entry was arrived at; both
earlier campaigns (`autoresearch/dr1-base-config`,
`autoresearch/dr1-base_omegak_w_wa-config`) are still unmerged, and their
`experiments.md` has never been on `main`.

See `program.md` for the full workflow (search → promote → train → eval).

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
- `prepare.py` — fixed data loading, z-score standardization, `evaluate_test_mse`
  metric. **Read-only.**
- `program.md` — the search/promotion protocol.
- `experiments.md` — running log of what was tried and why. Lives on the search
  BRANCH, not on `main` (see above), so a fresh checkout of `main` will not have
  one; each campaign starts its own.
- `dev/` — gitignored scratch for `screen.py`/`validate.py` `.tsv`/`.log` outputs.

Training is **not** done here — the real model is trained by the production
`train.py` (repo root) after promotion. (The old standalone sandbox trainer was
removed; it duplicated the production `train.py`.)

## Running a search

Uses the repo's conda `emulator` env — no `uv`.

```bash
cd ~/tracer-forecast-emulator/autoresearch
PY="$HOME/miniconda3/envs/emulator/bin/python"

# EMULATOR_DATA_DIR is REQUIRED in practice: prepare.py's built-in default
# predates the {data_release}/{cosmo_model}/{space}/{version} layout and points
# at a path that no longer exists.
export EMULATOR_DATA_DIR="$HOME/scratch/bedcosmo/num_tracers/emulator/bao/training_data/dr1/base/config/v2"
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
their quantities (e.g. `shapefit/training_data/dr1/base/covar/v4`):

```
bao:      {SCRATCH}/.../emulator/bao/training_data/{release}/{cosmo_model}/{config|fourier|covar}/{vN}
shapefit: {SCRATCH}/.../emulator/shapefit/training_data/{release}/{cosmo_model}/{covar|mean}/{vN}
```
