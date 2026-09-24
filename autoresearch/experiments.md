# experiments — autoresearch/shapefit-mean-v4

Architecture search for the ShapeFit **mean** emulator (the compressed ShapeFit
parameters' MEAN values `qiso, qap, f_sigmar, m`, relative to the fiducial
template — not errors) on `shapefit/training_data/dr1/base/mean/v4`
(generated from main `e1c3f17`, shapefit/§166). Branch cut from `main` @ `7ee7b16`.

- Inputs: `N_tracers, omega_cdm, omega_b, h, ln10A_s, n_s`. 16000 train / 4000
  test per tracer, no non-finite rows.
- Search tracer: LRG2. Production confirmation: LRG2 + QSO.
- Baseline to beat: shapefit `default` block (resnet width 32 / n_blocks 13 /
  expand 4, lr_gamma 0.5), found for covar/v3 and what `train.py` falls back to
  for any shapefit run today, including mean.
- GPU 1 only (`CUDA_VISIBLE_DEVICES=1`), several small processes concurrently.
  Wrappers: `dev/run_val.sh` (validate.py), `dev/run_train.sh` (train.py);
  aggregation `dev/agg.py` over the per-run `--jsonl` records. `dev/` is
  gitignored, so the tables below are the durable record.

LRG2 target ranges (train): qiso 0.64–1.99 (std 0.155), qap 0.84–1.20 (0.088),
f_sigmar 0.004–6.2 (1.05), m −2.11–1.22 (0.76). The box is wide: Om =
(omega_cdm+omega_b)/h² spans 0.03–0.99 and only ~22% of rows (879/4000 test)
fall in the DESI band 0.25–0.45.

## Harness gaps found (and how this campaign handles them)

These are harness problems, not campaign results; they should become a separate
`autoresearch/` PR (program.md: "a lesson about the HARNESS written only there is
lost").

1. **"phys" selection is inactive for mean targets.** `validate.py:phys_score`
   and `train.py:_phys_score` are defined only over `sigma_*` targets. With none
   present both return None and silently fall back to the standardized test MSE
   — `train.py` even prints `Saved best model (phys score: …)` while the number
   is the test MSE. So every best-epoch below is **test_mse-selected**, in both
   the sandbox and production (they agree with each other, which is what
   matters for parity). The decision metric is instead the per-target ABSOLUTE
   error p50/p90 from `validate.py --physical` (`util.emulator_per_target_error`
   gives absolute error for any non-`sigma_` column; q's are ≈1 so absolute ≈
   relative; m crosses zero so absolute is right). validate.py now prints a
   WARNING when this fallback happens.
   *Display quirk:* validate.py formats these absolute errors with `%`, i.e.
   "0.043%" means an absolute error of 4.3e-4. Tables here quote the raw
   absolute number.
2. **Schedule parity.** validate.py defaults to `--gamma 0.85` (bao); ShapeFit
   production uses `lr_gamma: 0.5`. Every run here passes `--gamma 0.5` unless a
   row says otherwise.
3. **No Om column.** Inputs are the omega basis, so `--om-band` silently found
   nothing. Sandbox edit on this branch: `validate.py` derives
   Om = (omega_cdm + omega_b)/h² when there is no Om column (omits neutrinos) and
   says so in the log. `summarize.py --band Om:…` has the same gap (prints
   "full box only"); not fixed here.
4. **`--epochs` stretches, it does not continue.** warmup + 10 cosine restarts
   scale to `--epochs`, so 20k is a slower schedule, not 10k more epochs of the
   same run. The plateau test below is therefore "does a 2x slower schedule
   reach a lower error", run from scratch each time.
5. **`EMULATOR_LOG_NORMALIZE=1` / `--log-normalize` is a strict no-op here.**
   `util.transform_emulator_targets_forward` symlogs only `sigma_*` columns, so
   for these targets the symlog arm is byte-identical to the raw arm (checked:
   16/4/4 seed 0, 200 epochs, identical test_mse 3.029e-04 and identical
   per-target p50 to 3 s.f. in both arms). There is nothing to decide; a
   `log_normalize: true` in the YAML would be meaningless for mean. Note
   f_sigmar spans 3 decades (0.004–6.2) — if relative error on f_sigmar ever
   matters, the transform machinery cannot currently express it.
6. **shapefit data path has a release segment.** autoresearch/README.md says
   shapefit data lives at `shapefit/training_data/{covar|mean}/{vN}`; on disk it
   is `shapefit/training_data/dr1/base/mean/v4`, so `train.py --data-dir v4`
   needs `--data-release dr1` (without it the path resolves to a non-existent
   `training_data/base/mean/v4`).
7. **Eval cadence.** train.py evaluates/selects every epoch, validate.py every
   `--eval-every` (default 500, which on a 10k/10-restart schedule does not even
   land on the cycle ends at 1450, 2400, …). All runs here use `--eval-every 50`.

`validate.py` sandbox edits on this branch (not for main as-is): derived-Om band;
per-eval physical p50 curve (`--physical` now prints per-target full/band p50 at
every eval); `--jsonl` per-run record incl. the curve; gamma/restarts logged to
MLflow params; the no-sigma fallback warning.

## Production path check

`train.py --analysis shapefit --quantity mean --data-release dr1 --data-dir v4
--tracer-bin LRG2 --epochs 3` (throwaway MLflow experiment
`shapefit_mean_v4_smoke`) runs end to end: falls back to `default`, trains,
selects on test_mse (labelled "phys score"), and the post-train `eval.py` path
scores against the held-out split with `quantity: mean` from the checkpoint;
generator drift check on 40 re-labelled rows: 0.000% on all four targets (the
editable install resolves `desilike_emulator` to the main checkout, same commit).
eval.py prints no per-target error table for mean (plots only), so production
runs are scored with `dev/score_ckpt.py` using the same decode and
`util.emulator_error_summary` as validate.py.

