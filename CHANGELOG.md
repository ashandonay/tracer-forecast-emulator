# Changelog

What each version of `tracer_forecast_emulator` changes for someone using the
package, newest first. Versions follow [Semantic Versioning](https://semver.org);
`AGENTS.md` (Versioning) says what each bump means here. The version itself
lives in `pyproject.toml`.

Each entry lists its changes under **Added**, **Changed**, **Fixed** and
**Removed** (whichever apply), and always ends with a **Labels** line. That line
says whether forecast outputs, and so the training labels, changed. If they did,
it names the analyses and quantities affected and whether existing datasets and
emulators need regenerating.

The reasoning behind pipeline choices is not recorded here: comments explain
the code as it is, and PR descriptions hold the reasons for each change.

## [0.2.0] - 2026-11-24

### Changed

- The data and run-output tree moved from `$SCRATCH/bedcosmo/num_tracers/emulator/`
  to `$SCRATCH/tracer-forecast-emulator/`, with the same layout below it
  (`{bao,shapefit}/{training_data,models,mlruns,logs,...}`).
  `scripts/move_data_root.sh --apply` moves an existing tree and rewrites the
  absolute artifact paths in its `mlruns/**/meta.yaml` (a dry run without the flag). Checkpoints that record the old `data_path` still find their
  test split: eval rebuilds the path from the checkpoint's release, cosmology
  model, quantity and version.
- `util.get_default_save_path` no longer raises when `SCRATCH` is unset; it uses
  the same `~/scratch` fallback as every other path.

### Added

- `util.data_root(analysis=None)`, the one place that root is defined.
  `TFE_DATA_ROOT` overrides it; the submit scripts honor it too.

**Labels:** unchanged.

## [0.1.2] - 2026-11-23

### Removed

- The per-analysis lab notebooks `bao/CHANGELOG.md` and
  `shapefit/CHANGELOG.md`. They remain in git history (last present at 0.1.1).
  Code comments, docstrings, help text, printed messages and READMEs no longer
  cite their sections; comments that narrated history now state what the code
  does and why.
- `bao/HOD.md`. The bias model it described is documented where it is
  implemented: `bao/core._hod_halo_props` and the Tinker helpers' docstrings,
  `hod.yaml` (parameters and their literature anchors) and a "Galaxy bias"
  entry in `bao/README.md`. Its assembly-bias table and its claim that f_sat
  feeds Σ_⊥ no longer matched the code.

### Changed

- The error `util.check_checkpoint_coords` raises for a checkpoint without
  `coords` no longer names a notebook section.
- `hod.yaml`'s header states the satellite occupation the code uses (a soft
  erf gate, not a hard step).

**Labels:** unchanged.

## [0.1.1] - 2026-11-23

### Added

- `forecast(analysis, tracer, N_tracers, *, quantity=None, **cosmology)`
  computes one forecast as `{target_name: float}`. It covers bao `fourier`
  (default), `fourier_thetacoords`, `config` and `lya`, and ShapeFit `covar`.
  It runs the training-data generator's own worker and task, so a forecast
  equals the label the generator would write.
- `predict(ckpt, inputs)` takes a checkpoint (path or loaded dict) and returns
  physical emulator outputs. It applies the full decode: `log_inputs`,
  standardization, `log_normalize`, `scale_expressions`. Inputs outside the
  training box raise `EmulatorExtrapolationWarning`.
- `emulator_box(ckpt)` returns a checkpoint's training box per input.
- All of the above are importable from the package root without importing
  torch, jax or desilike.

### Changed

- `eval.py` scores against `forecast` for the quantities `forecast` covers.
  For bao `covar` and ShapeFit `mean` it still scores against
  `util.get_pipeline`'s ground truth.
- `eval.py` and `plotting/check_nz_scaling.py` decode predictions through
  `predict`. The outputs are bit-identical to before.
- The bao data-generation drivers default to `--cosmo-model base`. They
  defaulted to `base_w_wa` (`generate_training_data.sh`) and
  `base_omegak_w_wa` (`submit_generate_training_data.sh`).
- The root `README.md` is now a task-ordered user's guide.

**Labels:** unchanged.

## [0.1.0]

Everything before this file existed. See `git log`; the per-analysis lab
notebooks (`bao/CHANGELOG.md`, `shapefit/CHANGELOG.md`) are in its history.
