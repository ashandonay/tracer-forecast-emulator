# autoresearch/shapefit-covar-v4 — experiment log

Architecture search for the ShapeFit **covar** emulator on the v4 dataset
(`{SCRATCH}/bedcosmo/num_tracers/emulator/shapefit/training_data/dr1/base/covar/v4`,
generated from main `e1c3f17`: windowed covariance + convolved derivatives, the
production cell). Branch cut from `main` @ `7ee7b16`.

Entry to beat: `shapefit/model_config.yaml` `default` — resnet width 32,
n_blocks 13, expand 4, raw targets (no log_normalize), lr 1e-3, 10 restarts,
lr_gamma 0.5, 10000 epochs. Found on covar/v3 (older, unwindowed labels).

Priority set for this campaign: **train until the phys score plateaus**. A config
is unconverged if its best epoch is in the last ~10% of the schedule while the
last restart cycles are still improving; finalists get their `--epochs` doubled
(10k -> 20k -> 40k ...) until the last doubling gains less than the seed scatter.

## Setup

```bash
export LD_LIBRARY_PATH=$HOME/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH SCRATCH=$HOME/scratch
export EMULATOR_DATA_DIR=$HOME/scratch/bedcosmo/num_tracers/emulator/shapefit/training_data/dr1/base/covar/v4
export EMULATOR_TRACER=LRG2        # QSO for the sparse-tracer checks
export CUDA_VISIBLE_DEVICES=0      # GPU 1 belongs to another campaign
python validate.py --physical --gamma 0.5 --epochs E --eval-every E/100 \
    --out dev/runs/<name>.tsv <config> --seeds <s>
python curves.py [--group] dev/logs/<pattern>.log     # plateau table
```

Every run: `--physical`, `--gamma 0.5`, `--eval-every` = 1% of the schedule (100
evaluation points whatever the length), one (config, seed) per process, 8
processes concurrently on GPU 0 (throughput saturates at ~8: 8 jobs x 0.46 s/epoch
and 16 jobs x 0.92 s/epoch give the same ~17 epochs/s for a 32/13/4 net; alone it
is 0.22 s/epoch).

Metric: `phys` = mean over the 4 sigma targets of the median |log10(pred/true)|
on rows with true sigma < 100 (validate.py's default `--select-metric phys`, the
metric train.py deploys on). 1e-3 in phys ~ 0.23% median relative error.

## Harness gaps found and handled (candidates for a separate autoresearch PR)

1. **Schedule parity: gamma.** validate.py defaults to `--gamma 0.85` (bao's);
   ShapeFit production uses `lr_gamma: 0.5`. Every run here passes `--gamma 0.5`.
2. **Schedule parity: the LR floor decayed with gamma.** validate.py's `lr_mult`
   computed `gamma**c * (final + (1-final)*cos)`, so the 1% floor decayed with the
   cycle's peak. train.py's `create_scheduler('lambda')` uses
   `final + (gamma**c - final)*cos` -- the floor `final_lr = 0.01*lr` is ABSOLUTE.
   At gamma 0.85 the two differ only late; at gamma 0.5 validate's cycle-5 floor
   was 3e-4*lr against production's 1e-2*lr, and from cycle 7 on (peak 0.5^7 <
   0.01) production's LR actually rises from the peak up to the floor within each
   cycle while validate's sat 30-100x lower. **Fixed on this branch** (validate.py
   `lr_mult` now uses train.py's formula). screen.py carries the same old formula.
3. **No Om column.** ShapeFit inputs are the omega basis, so `--om-band` found no
   `Om` column and band stats were silently absent. validate.py on this branch
   derives `Om = (omega_cdm + omega_b)/h^2` (no neutrino term, ~0.004 in Om) when
   `--band-param Om` is not a column, and prints which it used. Band = 0.25-0.45,
   ~22% of the test rows (n ~ 900 of 4000).
4. **`--epochs` stretches, it does not continue.** warmup + the 10 restart cycles
   are scaled to `--epochs`, so 20k is a slower schedule, not 10k + 10k more.
   Doubling tables below are therefore "same schedule shape, 2x the steps".
5. **screen.py still selects on test_mse** (rule 1 of program.md, fixed only in
   validate.py) and uses a single-cycle gamma-0.85 schedule. Not used here;
   pruning was done with validate.py at the production schedule instead.
7. **The documented shapefit train.py command no longer resolves.**
   program.md's `train.py --analysis shapefit --quantity covar --data-dir v3`
   (no `--data-release`) looks in `training_data/base/covar/vN`; the data now
   live under `training_data/dr1/base/covar/vN`. The first confirmation launch
   failed with FileNotFoundError (two failed MLflow runs in
   `shapefit_covar_v4_search`); pass `--data-release dr1`.
6. **Selection cadence.** train.py evaluates phys every epoch; validate.py every
   `--eval-every`. Runs here use 1% of the schedule, which slightly under-samples
   the minimum relative to production (a best-of-100 vs best-of-10000).

## Data notes (v4)

- 20000 rows/tracer, 16000 train / 4000 test; inputs `N_tracers, omega_cdm,
  omega_b, h, ln10A_s, n_s`; targets 4 `sigma_*` + 6 `rho_*`.
- **Degenerate-Fisher rows.** LRG2 has 213/16000 train rows (1.33%; test 1.25%)
  with sigma ~ 1e3-4e5 and every rho exactly +-1 with random signs -- a
  singular Fisher, not a measurement. They sit at high Om (0.42-0.99, median 0.82)
  and high ln10A_s. Same signature in LRG1 (0.32%), BGS (0.18%), LRG3 (0.05%);
  QSO and ELG2 have none (QSO's max sigma is 1.9). Outside these rows no sigma
  exceeds 2.2. The phys metric's detect cap (100) excludes them from selection;
  they still enter the training loss.
- Consequence for the RAW arm: raw sigma z-scoring is set by those rows (std of
  O(1e3)), so the bulk (sigma ~ 0.06) lives in a ~1e-5-wide sliver of
  standardized space. See E1.

## E1 — target-space arm (raw vs symlog), production 32/13/4 @ 10k epochs

Why: program.md requires screening both arms and deciding on physical-unit error.
Production `default` is the raw arm, chosen on v3 (no degenerate rows).

phys (selection metric, lower better) and sigma_* relative error averaged over the
4 sigma targets (p50/p90 full box; band = derived Om 0.25-0.45):

| tracer | arm | seeds | phys best (mean, range) | sig p50 | sig p90 | band p50 | band p90 |
|---|---|---|---|---|---|---|---|
| LRG2 | raw | 1 | 2.86 (x700 off) | 7250% | 6e4% | 8830% | 4e4% |
| LRG2 | symlog | 3 | 1.49e-3 (1.40-1.57) | 0.35% | 1.62% | 0.33% | 0.97% |
| QSO | raw | 3 | 3.19e-4 (3.13-3.27) | 0.073% | 1.22% | 0.108% | 0.81% |
| QSO | symlog | 3 | 3.50e-4 (3.42-3.55) | 0.081% | 0.34% | 0.084% | 0.30% |

- **LRG2 raw arm is dead**: the 1.3% degenerate rows set the raw z-score (std
  O(1e3)), so the bulk sigma (~0.06) is ~1e-5 standardized units wide and the net
  never resolves it -- best phys 2.86 (a factor ~700), the curve never settles.
  The production `default` (raw) cannot train LRG2 on v4 at all.
- **QSO** (no degenerate rows): raw wins p50 by ~10% but loses the tail 3.5x at
  full-box p90 and 2.5x at band p90 (raw max errors 40-100x; symlog 20-45%).
- Decision: **symlog (`log_normalize: true`)** -- one `default` block serves all
  six tracers and the raw arm fails on the four with degenerate rows.
- **Nothing converged at 10k**: every run's best is the last evaluation (epoch
  10000) and every restart cycle still improves on the previous one (LRG2 cycle
  minima 4.9e-3 -> 1.6e-3, still -5% per cycle at the end). The production
  schedule is truncated on v4; the doubling series is required.


## E2 — capacity ladder, LRG2, symlog, 10k epochs (production schedule), 2 seeds

Why: bracket the knee on both sides at the production schedule, before the
doubling series. All at expand 4. `frac` = best epoch / schedule; 1.00 means the
best was the final evaluation. sig = mean over the 4 sigma targets.

| width x n_blocks | params | phys mean (min-max) | spread | frac | sig p50 | band p50 | band p90 |
|---|---|---|---|---|---|---|---|
| 16 x 8  | 17k  | 9.97e-3 (9.23-10.7e-3) | 15% | 1.00 | 2.33% | 1.96% | 5.75% |
| 32 x 4  | 34k  | 6.19e-3 (6.12-6.27) | 2.5% | 1.00 | 1.45% | 1.25% | 3.70% |
| 48 x 4  | 76k  | 3.35e-3 (3.25-3.45) | 6% | 1.00 | 0.79% | 0.67% | 1.99% |
| 48 x 8  | 150k | 1.59e-3 (1.58-1.61) | 2% | 1.00 | 0.37% | 0.34% | 1.04% |
| 16 x 13 | 28k  | 4.92e-3 (4.91-4.93) | 0.4% | 0.98 | 1.15% | 1.04% | 2.93% |
| 24 x 8  | 38k  | 5.14e-3 (4.66-5.62) | 19% | 0.99 | 1.20% | 1.00% | 2.96% |
| 24 x 13 | 62k  | 2.48e-3 (2.22-2.74) | 21% | 1.00 | 0.58% | 0.51% | 1.55% |
| 32 x 8  | 67k  | 2.49e-3 (2.41-2.57) | 6.5% | 1.00 | 0.58% | 0.52% | 1.52% |
| 32 x 13 (prod shape) | 109k | 1.49e-3 (1.40-1.57), 3 seeds | 11% | 1.00 | 0.35% | 0.33% | 0.97% |
| 32 x 20 | 168k | 1.08e-3 (1.03-1.14), 3 seeds | 10% | 1.00 | 0.25% | 0.24% | 0.70% |
| 48 x 13 | 244k | 1.02e-3 (0.86-1.17), 3 seeds | 31% | 1.00 | 0.24% | 0.22% | 0.66% |
| 64 x 13 | 432k | 8.84e-4 (8.41-9.27) | 10% | 1.00 | 0.21% | 0.19% | 0.60% |
| 48 x 20 | 374k | 8.17e-4 (7.55-8.79) | 15% | 1.00 | 0.19% | 0.17% | 0.53% |
| 96 x 13 | 966k | 8.75e-4 (7.27-10.2) | 34% | 1.00 | 0.21% | 0.19% | 0.62% |
| 64 x 4  | 133k | 2.25e-3 (2.19-2.31) | 5.5% | 1.00 | 0.53% | 0.46% | 1.30% |
| 64 x 8  | 266k | 1.29e-3 (1.09-1.50) | 32% | 1.00 | 0.30% | 0.27% | 0.84% |

- Low side is bracketed: everything below ~100k params is 1.7-7x worse than
  32/13. (w16/24 x 4 and 32 x 2 were dropped from the queue as dominated.)
- High side is NOT bracketed at 10k: error still falls with capacity (32/13 ->
  32/20 -> 48/13), depth matters more than width at fixed params (64x4 133k is
  worse than 32x13 109k; 64x8 266k is worse than 48x13 244k).
- **Every run's best is its last evaluation** -- all are schedule-truncated.
  Upper ladder (48/20, 64/13, 96/13) and the doubling series queued.
- Upper ladder at 10k: 48/20, 64/13 and 96/13 (374k-966k params) land at
  8.2-8.8e-4 against 48/13's 1.02e-3 (0.86-1.17) -- inside 48/13's own seed
  spread (31%), and flat from 432k to 966k params. At the production schedule
  the knee is ~48/13: past it, capacity buys nothing distinguishable.
  64/13 is carried into the doubling series as the upper neighbour.

## E3 — doubling series (plateau test), LRG2 symlog, 3 seeds each

Same schedule shape, `--epochs` doubled (warmup and all 10 cycles stretch).

| config | 10k | 20k | gain 10k->20k | 40k |
|---|---|---|---|---|
| 32/13/4 (prod shape) | 1.49e-3 (1.40-1.57) | 8.73e-4 (8.22-9.56) | -42% | 5.62e-4 (5.06-6.26), -36% |
| 48/13/4 | 1.02e-3 (0.86-1.17) | 5.84e-4 (5.64-6.03) | -43% | 4.72e-4 (4.43-5.19), -19% |
| 64/13/4 | 8.84e-4 (8.41-9.27), 2 seeds | 5.78e-4 (5.31-6.16) | -35% | -- |

sig p50 / band p50 / band p90 at 20k: 32/13 0.20% / 0.18% / 0.57%;
48/13 0.14% / 0.12% / 0.39%.

- The doubling gain (-42%) is far outside the seed scatter (6-15%): **10k is
  nowhere near the plateau on v4**. Both 20k runs still have their best at the
  final evaluation. 48/13 keeps a ~1.5x lead over 32/13 at both lengths, so the
  capacity ordering is not a convergence-rate artefact so far.

## E4 — deliberate gamma test: gamma 0.85 vs 0.5, 48/13, 10k, 3 seeds

Why: if a slower LR decay converged in fewer epochs, the plateau could be reached
more cheaply than by doubling. (Deliberately NOT production's gamma.)

| gamma | phys mean (min-max) | sig p50 | band p50 | band p90 |
|---|---|---|---|---|
| 0.5 (prod) | 1.02e-3 (0.86-1.17) | 0.24% | 0.22% | 0.66% |
| 0.85 | 1.79e-3 (1.51-2.09) | 0.35% | 0.33% | 0.96% |

gamma 0.85 is ~1.75x worse at equal epochs, so production's 0.5 stays; the
planned 0.85 x 20k runs were dropped. Longer schedules, not a slower decay.

## DATASET SWITCH (2026-09-24 23:16 PDT): v4 filtered in place; old data is `old_v4`

The degenerate rows (any sigma > 100; exactly the rows with all six |rho| at the
clip) were dropped from covar/v4 in place: LRG2 16000/4000 -> 15787/3950, BGS
15971/3996, LRG1 15949/3986, LRG3 15992/3998; ELG2 and QSO unchanged. Kept rows
are bit-identical, same order. The unfiltered original is preserved as
`.../shapefit/training_data/dr1/base/covar/old_v4`. Cause: samples whose Fisher
is not positive definite (the data covariance goes indefinite where REPT's
P(k,mu) turns negative at high growth rate); main PR #59 now rejects them at
generation (shapefit/§167).

Bookkeeping for this log:
- **Every result in E1-E4, and every run named `arm_*`, `lad_*`, `dbl*`, `g085_*`,
  used the UNFILTERED data (now `old_v4`)** -- all were launched before 23:16
  (latest start 22:23) and load data once at start.
- Runs continuing those series after the switch point `EMULATOR_DATA_DIR` at
  `old_v4` explicitly so they stay comparable.
- Runs prefixed `f_` use the FILTERED v4. The final recommendation and the
  production confirmation are made on the filtered v4.
- The phys selection metric excludes true sigma >= 100 anyway, so on LRG2 it is
  scored on the same test rows before and after the filter (one exception: one
  degenerate LRG2 test row has a single sigma of 57.6 < 100, so it entered one
  target's median before -- 1 row in ~3950, negligible); only the
  TRAINING set differs (and the raw arm's z-score, which those rows dominated).
- QSO (and ELG2) data did not change, so the QSO rows of E1 stand for filtered v4.

### E3 outcome — plateau series STOPPED by user decision (2026-09-25 ~00:50)

All on old_v4 (unfiltered). sig p50 / band p50 / band p90 at 40k: 32/13 0.13% /
0.12% / 0.38%; 48/13 0.11% / 0.10% / 0.32%. 64/13 at 20k: 0.135% / 0.12% / 0.39%.

- 20k -> 40k still gained 19% (48/13) and 36% (32/13), against seed spreads of
  16-21%: 48/13 was approaching but had not met the "last doubling within the
  scatter" criterion; 32/13 clearly had not. Every 40k run still had its best at
  the last evaluation. An 80k series for 48/13 (3 seeds) was running at 25% of
  its schedule (1.05e-3 at that point, not comparable to a finished run) when it
  was killed.
- 64/13 = 48/13 at 20k (5.78e-4 vs 5.84e-4): the extra capacity above 48/13 buys
  nothing even with a longer schedule, so the capacity knee is stable in the
  schedule length -- it does not move up as training gets longer.
- The gap between capacities shrinks with schedule length (32/13 vs 48/13:
  1.46x at 10k, 1.49x at 20k, 1.19x at 40k): the smaller net is partly
  convergence-rate limited, as program.md warns.
- **User decision**: stop pursuing the plateau (more epochs always help) and
  settle on a reasonable config at ~10k epochs on the FILTERED v4 -- not too
  big, passable on target error. E5 onward.

## E5 — consistency check on FILTERED v4, 10k epochs, gamma 0.5, 3 seeds (runs `f_*`)

Why (user direction, 2026-09-25): settle on a reasonable config at 10k on the
filtered data after checking the old_v4 findings still hold. sigma = relative
error in %, rho = absolute error x100, both averaged over the targets of that
family; b = Om band 0.25-0.45 (derived Om).

| data | tracer | config | arm | phys mean (spread) | sig p50 | sig p90 | sig bp50 | sig bp90 | rho p50 | rho p90 | rho bp50 | rho bp90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| filtered | LRG2 | 48/13 | raw | 3.69e-4 (1%) | 0.085 | 0.937 | 0.081 | 0.403 | 0.053 | 0.323 | 0.048 | 0.187 |
| filtered | LRG2 | 48/13 | symlog | 3.97e-4 (5%) | 0.091 | 0.662 | 0.075 | 0.270 | 0.056 | 0.357 | 0.049 | 0.188 |
| filtered | LRG2 | 32/13 | raw | 5.82e-4 (3%) | 0.134 | 1.284 | 0.135 | 0.639 | 0.079 | 0.384 | 0.073 | 0.251 |
| filtered | LRG2 | 32/13 | symlog | 6.92e-4 (5%) | 0.159 | 0.779 | 0.143 | 0.457 | 0.089 | 0.440 | 0.083 | 0.280 |
| filtered | LRG2 | 32/8 | raw | 9.97e-4 (17%) | 0.230 | 1.959 | 0.232 | 1.071 | 0.130 | 0.599 | 0.125 | 0.400 |
| filtered | LRG2 | 24/13 | raw | 9.74e-4 (9%) | 0.224 | 1.765 | 0.228 | 1.053 | 0.125 | 0.540 | 0.121 | 0.374 |
| old_v4 | LRG2 | 48/13 | symlog | 1.02e-3 (31%) | 0.239 | 1.240 | 0.216 | 0.655 | 0.130 | 0.696 | 0.127 | 0.410 |
| old_v4 | LRG2 | 32/13 | symlog | 1.49e-3 (11%) | 0.350 | 1.619 | 0.331 | 0.969 | 0.194 | 0.900 | 0.205 | 0.608 |
| old_v4 | LRG2 | 32/8 | symlog | 2.49e-3 (7%), 2 seeds | 0.584 | 2.596 | 0.521 | 1.515 | 0.324 | 1.464 | 0.318 | 0.935 |
| old_v4 | LRG2 | 24/13 | symlog | 2.48e-3 (21%), 2 seeds | 0.581 | 2.453 | 0.512 | 1.551 | 0.296 | 1.366 | 0.292 | 0.875 |
| old_v4 | LRG2 | 32/13 | raw | 2.86 (1 seed) | 7250 | 6e4 | 8830 | 4e4 | -- | -- | -- | -- |
| same | QSO | 32/13 | raw | 3.19e-4 (4%) | 0.073 | 1.223 | 0.108 | 0.805 | 0.024 | 0.129 | 0.029 | 0.121 |
| same | QSO | 32/13 | symlog | 3.50e-4 (4%) | 0.081 | 0.331 | 0.084 | 0.304 | 0.026 | 0.139 | 0.032 | 0.131 |

(QSO did not change under the filter, so its E1 numbers are the filtered-v4 numbers.)

Consistency with old_v4:
- **Capacity ordering holds**: 24/13 ~ 32/8 < 32/13 < 48/13 in both datasets.
  32/13 vs 48/13 in phys: 1.46x on old_v4 (symlog); 1.74x (symlog) / 1.58x
  (raw) on filtered.
- **Filtering alone is a 2.2-2.6x gain in the symlog arm** (48/13 1.02e-3 ->
  3.97e-4; 32/13 1.49e-3 -> 6.92e-4) -- the 1.3% degenerate rows were costing the
  bulk fit even with symlog, not just the raw z-score. Seed spreads also shrink
  (48/13 31% -> 5%).
- **Arm**: the raw arm is no longer dead on LRG2. It now shows the same
  signature QSO showed in E1: raw wins the median (phys -16%, sig p50 -16%,
  rho slightly better), symlog wins the tail (sig p90 1.28% -> 0.78%, band p90
  0.64% -> 0.46%). On QSO raw's tail is 3.7x worse full-box and 2.6x in band.

Pick (user's criteria: smallest net whose band-p90 sigma is within ~1.5x of
48/13's at 10k -- roughly band p50 < ~0.3%, p90 < ~1%; arm at least as good on
LRG2 and not worse in the QSO tail, tail-safe on conflict):
- **32/13/4** is the smallest net that clears the absolute bar with margin
  (symlog band p50 0.143%, band p90 0.457%). 24/13 and 32/8 (both raw, ~1.05%
  band p90) fail it. Relative to 48/13 in the same arm its band p90 is 1.69x
  (symlog) / 1.59x (raw): slightly over the ~1.5x guide, which 48/13 (2.2x the
  parameters) would buy back.
- **symlog (`log_normalize: true`)**: the arms conflict on LRG2 (raw median,
  symlog tail) and symlog is decisively safer in the QSO tail, so the tie-break
  goes to symlog.
