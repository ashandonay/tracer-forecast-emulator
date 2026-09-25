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

## Context: how small is "small"?

For scale, the ShapeFit statistical errors these means feed into (covar/v4,
LRG2 test split, median σ in the DESI Om band): σ_qiso 0.037, σ_qap 0.066,
σ_f_sigmar 0.067, σ_m 0.080 (QSO: 0.066 / 0.114 / 0.066 / 0.091). Every
architecture below has p50 absolute error 2–3 orders of magnitude under σ, so
the search is about the noise floor of the fit, not about whether the emulator
is usable.

## Phase 1 — capacity ladder, 10k epochs (production schedule), LRG2

`validate.py --physical --gamma 0.5 --eval-every 50`, one process per (config,
seed), 12 concurrent on GPU 1. Selection = test_mse (fallback, see gap 1).
Absolute error at the selected epoch; mean ± half-range over seeds 0,1,2.
`best@` = selected epoch / schedule length. On every row the test_mse-selected
epoch's mean-over-targets p50 is within 3% of the minimum over all evals (what a
physical selection would pick), so on this data the test_mse fallback does NOT
mis-select.

Full box:

| model (w/b/e) | params | qiso p50 | qap p50 | f_sigmar p50 | m p50 | mean p50 | test_mse | best@ |
|---|---|---|---|---|---|---|---|---|
| 8/2/4   |   1196 | 8.15e-05±1.1e-05 | 5.35e-05±1.3e-05 | 8.13e-04±9.2e-05 | 4.16e-04±1.3e-04 | 3.41e-04±3.9e-05 | 1.79e-06 | 0.98 |
| 16/2/4  |   4436 | 3.31e-05±6.0e-06 | 1.91e-05±1.6e-06 | 2.79e-04±3.0e-05 | 1.55e-04±2.5e-05 | 1.21e-04±1.3e-05 | 3.13e-07 | 0.99 |
| 16/4/4  |   8692 | 2.13e-05±3.9e-07 | 1.36e-05±9.2e-07 | 1.64e-04±9.2e-06 | 9.51e-05±7.6e-06 | 7.35e-05±4.4e-06 | 1.53e-07 | 0.97 |
| 24/4/4  |  19180 | 1.80e-05±6.3e-07 | 1.10e-05±1.2e-07 | 1.25e-04±1.6e-05 | 8.92e-05±8.8e-06 | 6.09e-05±6.1e-06 | 1.02e-07 | 0.99 |
| 32/4/4  |  33764 | 1.30e-05±8.6e-07 | 8.94e-06±7.8e-07 | 1.03e-04±1.2e-05 | 6.92e-05±6.3e-06 | 4.84e-05±4.4e-06 | 7.05e-08 | 0.99 |
| 32/8/4  |  67172 | 1.07e-05±1.2e-06 | 6.59e-06±8.8e-07 | 8.07e-05±6.3e-06 | 4.96e-05±1.0e-05 | 3.69e-05±3.9e-06 | 5.21e-08 | 0.99 |
| **32/13/4 (baseline)** | 108932 | 9.45e-06±5.4e-07 | 5.43e-06±1.5e-07 | 7.25e-05±3.4e-06 | 4.09e-05±4.8e-06 | 3.21e-05±2.0e-06 | 3.66e-08 | 0.98 |
| 48/6/4  | 112564 | 9.34e-06±6.6e-07 | 5.46e-06±3.0e-07 | 7.01e-05±1.3e-06 | 4.68e-05±2.5e-06 | 3.29e-05±1.1e-06 | 4.70e-08 | 0.99 |
| 64/4/4  | 133060 | 1.02e-05±2.7e-07 | 6.06e-06±6.0e-07 | 7.02e-05±4.7e-06 | 4.64e-05±9.4e-07 | 3.32e-05±1.4e-06 | 6.71e-08 | 0.97 |
| 64/8/4  | 265412 | 8.58e-06±6.0e-07 | 5.36e-06±1.2e-07 | 5.98e-05±5.5e-06 | 3.78e-05±1.2e-06 | 2.79e-05±1.8e-06 | 6.11e-08 | 0.98 |
| 96/6/4  | 446308 | 8.42e-06±3.0e-07 | 4.63e-06±1.5e-07 | 5.81e-05±4.5e-06 | 3.65e-05±3.4e-06 | 2.69e-05±2.0e-06 | 9.50e-08 | 0.98 |

DESI band (derived Om 0.25–0.45, n=879), mean-over-targets p50: 8/2 3.31e-04,
16/2 1.13e-04, 16/4 6.91e-05, 24/4 5.56e-05, 32/4 4.24e-05, 32/8 3.43e-05,
32/13 2.89e-05, 48/6 3.02e-05, 64/4 3.00e-05, 64/8 2.51e-05, 96/6 2.44e-05 —
same ordering as the full box, ~10% lower. The band is not a different regime
for mean targets; f_sigmar dominates the mean in both.

Per-restart-cycle minimum of the mean-over-targets p50 (full box, seed mean),
cycles 1..10:

```
8/2    7.60e-04 5.19e-04 4.19e-04 3.83e-04 3.63e-04 3.52e-04 3.44e-04 3.39e-04 3.37e-04 3.36e-04
16/4   1.94e-04 1.37e-04 1.10e-04 9.18e-05 8.36e-05 7.92e-05 7.61e-05 7.45e-05 7.34e-05 7.31e-05
32/4   1.53e-04 1.06e-04 8.01e-05 6.73e-05 5.90e-05 5.45e-05 5.13e-05 4.99e-05 4.90e-05 4.84e-05
32/8   1.12e-04 8.23e-05 6.38e-05 5.25e-05 4.65e-05 4.19e-05 3.93e-05 3.81e-05 3.72e-05 3.68e-05
32/13  1.06e-04 7.62e-05 5.68e-05 4.62e-05 4.00e-05 3.62e-05 3.40e-05 3.25e-05 3.18e-05 3.13e-05
48/6   1.12e-04 7.52e-05 6.07e-05 4.74e-05 4.09e-05 3.70e-05 3.50e-05 3.39e-05 3.31e-05 3.27e-05
64/8   9.12e-05 6.70e-05 5.11e-05 4.06e-05 3.52e-05 3.19e-05 2.97e-05 2.87e-05 2.80e-05 2.77e-05
96/6   8.60e-05 6.67e-05 4.87e-05 3.85e-05 3.38e-05 3.06e-05 2.84e-05 2.75e-05 2.68e-05 2.65e-05
```

Reading:
- **Nothing is converged at 10k.** Every best epoch is in the last 3% of the
  schedule and every curve still falls across the last cycles. With gamma 0.5
  the peak LR of cycle 10 is 0.5^9 ≈ 2e-3 of the first, so late cycles are
  small refinements and the best epoch will sit at the end of ANY gamma-0.5
  schedule. The "best epoch in the last 10%" test cannot tell converged from
  not converged here, so the doubling test decides.
- Error falls monotonically with capacity with no knee inside the ladder: 8/2 →
  32/13 is 10x; 32/13 → 96/6 (4x params) another ~16%, just outside the seed
  spread. At 10k, capacity and convergence rate are confounded (the
  program.md warning), so no architecture decision is made here.
- 48/6 and 64/4 match 32/13 at similar or greater params but with 6 and 4
  blocks instead of 13, which is much cheaper per step on a launch-bound net.
- Phase 2 carries a spread from 16/4 up to 96/6 into doubled schedules.

## Tooling: seedbatch.py (S seeds in one process)

Phase 1 took ~3 h of GPU 1. Doubling to 40k–80k would take days with one process
per seed, because the nets are launch-bound. `autoresearch/seedbatch.py`
trains the S seeds of one config as stacked parameters (batched matmuls via
`baddbmm`):

- per-seed init, with the same `torch.manual_seed(s)` construction;
- per-seed data order, from its own CUDA generator seeded with s (the same Philox
  stream `torch.cuda.manual_seed(s)` gives validate.py);
- per-seed loss mean;
- per-seed grad clipping;
- fused AdamW.

`--graph` additionally captures the full-batch step as a CUDA graph.
Evaluation, selection and records reuse validate.py's functions, and its records
aggregate with validate.py's.

Equivalence (LRG2, 32/13/4, 1000 epochs, gamma 0.5):

| driver | s0 best test_mse | s1 | s2 |
|---|---|---|---|
| validate.py (one seed/process) | 3.735e-06 @900 | – | – |
| seedbatch.py eager | 3.848e-06 @900 | 3.193e-06 | 4.473e-06 |
| seedbatch.py --graph | 3.707e-06 @900 | 3.160e-06 | 4.472e-06 |

At 200 epochs (16/4/4), seedbatch reproduces validate.py's s0 test_mse to all
printed digits (3.029e-04). By 1000 epochs, float-rounding differences between
batched and single matmuls have grown to ~3%, well inside the seed spread
(3.2–4.5e-06). So seedbatch is statistically equivalent, not bitwise. Speed,
solo on GPU 1, 3 seeds, 32/13/4: eager 25 s/100 epochs, graph 17 s/100 epochs,
vs ~22 s/100 epochs for ONE seed in validate.py. That is ~4x the throughput;
6 seeds in graph mode take 22 s/100 epochs.

A dead end, recorded so nobody repeats it: running several configs in ONE
process, each with its own CUDA graph replayed on its own stream (so the tiny
kernels of different configs overlap), gave ~1.7x aggregate throughput over
separate processes, and bitwise-identical results on a 200-epoch check. It
crashed within 100–200 epochs every time more than one runner shared a process
(segfault inside `CUDAGraph.replay`, or `illegal memory access`), even with a
device-wide sync and a per-runner capture stream. It was reverted. Only the
single-config-per-process graph mode is used; it ran 7 concurrent 20k jobs for
over an hour without a fault before those were restarted.

Throughput note: with graphs, the GPU (not Python launch overhead) is the
bottleneck. N concurrent processes time-slice it for about the same aggregate
throughput as one, so running 13 processes at once changes only which result
arrives first.

## Phase 2 — schedule doubling (plateau test), LRG2

seedbatch.py `--graph --physical --gamma 0.5 --eval-every 50`, seeds 0,1,2, one
process per (config, epochs), all 13 concurrent on GPU 1:

- 20k: 16/4, 32/4, 32/8, 32/13 (baseline), 48/6, 64/8, 96/6
- 40k: 32/8, 32/13, 48/6, 64/8
- 80k: 32/13, 64/8

The 10k point for every config is phase 1 (validate.py). Two earlier launches
of this phase were stopped and restarted: the first to reorder the queue, the
second to try the multi-stream mode above. Neither produced results, so none are
quoted.

64/8 at 80k was stopped after ~600 epochs to give the rest of the phase GPU time.
It runs only if 64/8 is still improving between 20k and 40k. Rate with 12
processes sharing GPU 1: 32/13 manages ~0.5 epochs/s per process, so the 20k
set needs ~11 h of wall time. The 40k and 80k runs speed up as the others finish.

**First 20k results (the 4-block nets finish first):** mean-over-targets p50,
full box:

| model | 10k | 20k | change |
|---|---|---|---|
| 16/4/4 | 7.35e-05±4.4e-06 | 4.58e-05±3.8e-06 | −38% |
| 32/4/4 | 4.84e-05±4.4e-06 | 2.66e-05±2.2e-06 | −45% |

The doubling gain is 10x the seed spread. 32/4 at 20k (34k params) already beats
the 32/13 baseline at 10k (3.21e-05). Schedule length matters more than
capacity on this data, so the phase-1 ranking tells us little. Added right away
because they are cheap: 32/4 at 40k and 80k, 16/4 at 40k (`dev/launch_p2c.sh`).

### Plateau series STOPPED by user decision (2026-09-25)

The user changed the goal: settle on a *reasonable* mean config at the
production 10k schedule (small and passable, not the absolute best, since more
epochs always help), then stop. mean/v4 was not filtered (there is no Fisher in
the mean pipeline), so the phase-1 10k ladder is the consistency baseline. All
40k/80k runs, and the 64/8 and 96/6 20k runs, were killed. 32/13 at 20k was
allowed to finish (it was 50 epochs from the end). Here is what was measured, so
the gain from longer schedules is on record.

Completed schedules, mean-over-targets p50 (full box, test_mse-selected epoch,
seeds 0,1,2):

| model | 10k | 20k | 40k |
|---|---|---|---|
| 16/4/4  | 7.35e-05±4.4e-06 | 4.58e-05±3.8e-06 | 2.62e-05±1.9e-06 |
| 32/4/4  | 4.84e-05±4.4e-06 | 2.66e-05±2.2e-06 | (stopped) |
| 32/8/4  | 3.69e-05±3.9e-06 | 2.07e-05±2.3e-06 | (stopped) |
| 32/13/4 | 3.21e-05±2.0e-06 | 1.89e-05±1.2e-06 | (stopped) |
| 48/6/4  | 3.29e-05±1.1e-06 | 3.20e-05±2.2e-05 * | (stopped) |

\* One seed's test_mse-selected epoch was 2900/20000 (mean p50 6.0e-05). The
physically best epoch for that seed was 19600 (1.76e-05). The other two seeds
selected 1.87e-05 and 1.70e-05, so the 48/6 physical-oracle mean at 20k is
1.74e-05. Across all 51 seed-runs in this campaign, this is the only case where
test_mse selection landed away from the end of the schedule. It is the program.md
rule-1 hazard (selection metric ≠ decision metric) showing up for mean targets:
an outlier-dominated standardized MSE preferred an early checkpoint that is 3.4x
worse on the physical p50. So "phys is inactive → test_mse" is not harmless here
either, and belongs in the harness PR.

Every doubling cut the error by 40–45% at every capacity, 10x the seed spread;
no plateau was reached by 40k. Where the stopped runs were when killed (current
mean p50, seed mean; NOT a selected checkpoint): 32/4@40k at epoch 30400:
1.79e-05; 32/8@40k at 31850: 1.26e-05; 48/6@40k at 29050: 1.52e-05; 32/13@40k at
19950: 2.54e-05. The runs stopped at 50–75% of the schedule, i.e. mid-cycle
at higher LR, so the final values would have been lower.

**Converged schedule: not established (stopped by user decision).** The data
says only that it is > 40k epochs for every capacity tried, with no sign of
flattening.

## Decision: `mean` block = resnet 64/4/4 at 10k epochs

From phase 1 at 10k (full box, mean-over-targets p50), the best is 96/6/4 at
2.69e-05. Configs within 1.5x (≤ 4.0e-05): 32/8 (3.69e-05, 8 blocks), 32/13
(3.21e-05, 13 blocks), 48/6 (3.29e-05, 6 blocks), 64/4 (3.32e-05, 4 blocks),
64/8, 96/6. The next step down, 32/4 (4.84e-05), is 1.8x the best, outside.
**64/4/4** (133k params) is inside the seed spread of the 32/13/4 default
(3.32e-05±1.4e-06 vs 3.21e-05±2.0e-06) with 4 residual blocks instead of 13. On
these launch-bound nets the step time scales with block count, so it trains about
3x faster per epoch. Its per-target p50 (qiso 1.0e-05, qap 6.1e-06, f_sigmar
7.0e-05, m 4.6e-05) and p90 (3.2e-05, 1.9e-05, 2.2e-04, 1.8e-04) are ~1e-3 of
the ShapeFit sigmas (0.04–0.08 at LRG2).

A separate block is needed: `default` is shared with covar, which is settling
its own config, so mean gets its own `mean:` key in `shapefit/model_config.yaml`
(on this branch), selected with `train.py --quantity mean --nn-model mean`.
Without `--nn-model`, train.py uses `--cosmo-model` (`base`) as the key and falls
back to `default`.

## Production confirmation (train.py, `--nn-model mean`, 10k epochs, seed 0)

```
train.py --analysis shapefit --quantity mean --data-release dr1 --data-dir v4 \
    --tracer-bin {LRG2,QSO} --nn-model mean --epochs 10000 \
    --mlflow-exp shapefit_mean_v4_search
```

Runs: LRG2 `2541d4715aa74cc6bc3a19995915e6d5`, QSO
`d9c92ee5dff645fc8bf0a2ee12be8d64` (shapefit mlruns, experiment
`shapefit_mean_v4_search`). Scored on each tracer's own test split with
`dev/score_ckpt.py`, which uses the same decode and `util.emulator_error_summary`
as validate.py (absolute error). Only the chosen config was confirmed; the
neighbour runs were dropped under the revised goal.

| tracer | best epoch | qiso p50 | qap p50 | f_sigmar p50 | m p50 | mean p50 | band mean p50 |
|---|---|---|---|---|---|---|---|
| LRG2 | 9131 | 8.9e-06 | 6.1e-06 | 6.8e-05 | 4.3e-05 | 3.15e-05 | 2.71e-05 |
| QSO  | 9056 | 7.7e-06 | 7.7e-06 | 4.6e-05 | 4.3e-05 | 2.60e-05 | 2.47e-05 |

p90 (full box): LRG2 2.9e-05 / 1.9e-05 / 2.1e-04 / 1.7e-04; QSO 2.4e-05 /
2.6e-05 / 1.4e-04 / 1.6e-04.

LRG2 production (3.15e-05) agrees with the sandbox 64/4/4 at 10k
(3.32e-05±1.4e-06, 3 seeds), so the sandbox is not optimistic. The 32/13/4
default measured 3.21e-05±2.0e-06 in the same sandbox. Both runs went end to
end:

- training selected on test_mse, printed as "phys score";
- the post-train eval read `quantity: mean` from the checkpoint and scored the
  held-out split;
- the generator drift check on 40 re-labelled rows gave 0.000% on all four
  targets for both tracers.

eval.py prints plots only, with no per-target table for mean, hence
score_ckpt.py.

## Harness PR list (for a separate autoresearch PR, not this branch)

1. `phys` selection (validate.py and train.py) is undefined without `sigma_`
   targets and silently falls back to standardized test_mse; train.py even labels
   it "phys score". That fallback mis-selected once in 51 seed-runs (48/6@20k s1:
   epoch 2900, 3.4x worse physical p50 than the end of the schedule). Mean
   targets need a physical selection metric, e.g. the median absolute error over
   targets, per util.emulator_per_target_error.
2. validate.py defaults to `--gamma 0.85` (bao); ShapeFit production uses 0.5.
3. `--om-band` / `summarize.py --band` find no Om column for the omega-basis
   inputs; derive Om (done in the sandbox on this branch).
4. `--epochs` stretches the whole restart schedule; worth saying in `--help`
   and program.md.
5. `EMULATOR_LOG_NORMALIZE` / `--log-normalize` is a no-op for non-`sigma_`
   targets (f_sigmar spans 3 decades).
6. autoresearch/README.md gives the wrong shapefit data layout: it is
   `shapefit/training_data/dr1/base/{mean,covar}/vN`, and `train.py` needs
   `--data-release dr1`.
7. validate.py's `--eval-every` default (500) misses the restart-cycle ends;
   train.py evaluates every epoch.
8. validate.py prints absolute errors with a `%` sign.
9. eval.py has no per-target physical table for shapefit mean.
10. seedbatch.py (stacked seeds + CUDA graph, ~4x throughput) is a candidate
    for the harness. Running several graphs in one process on separate streams
    segfaults and should not be attempted.

