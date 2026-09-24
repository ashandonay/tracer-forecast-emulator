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
| QSO | symlog | 1 (+2 pending) | 3.55e-4 | 0.082% | 0.34% | 0.085% | 0.32% |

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

