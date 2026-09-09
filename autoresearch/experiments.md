# autoresearch experiments — `dr1_base_fourier`

Search branch: `autoresearch/dr1-base-fourier`.
Goal: an architecture + schedule entry for `bao/model_config.yaml` keyed
`dr1_base_fourier`, for the DR1 base-cosmology **Fourier-space** σ-emulator.

## Data provenance (verified before the search)

| | |
|---|---|
| `EMULATOR_DATA_DIR` | `$SCRATCH/bedcosmo/num_tracers/emulator/bao/training_data/dr1/base/fourier/v2` |
| Samples | 10 000/tracer (8 000 train / 2 000 test), all 6 DR1 bins |
| Generated | 2026-09-07, `logs/gen_2026-09-07/run.sh` → `run fourier 2 32 --windowed` |
| Covariance | **WINDOWED (thecov kernels, kmax 0.3)** — confirmed in the header of all 6 `fourier_{TRACER}.log` |
| Inputs (3) | `N_tracers`, `Om`, `hrdrag` |
| Targets | `sigma_DH_over_rd`, `sigma_DM_over_rd`, `rho_DH_DM` (BGS/QSO: `sigma_DV_over_rd` only, out_dim 1) |
| Search tracer | LRG2 (3 outputs; convention from the `dr1_base_config` campaign) |

`fourier/v1` (2026-09-03, 4 000/tracer) is the earlier, smaller set and is
**not** used here — v2 is both larger and the windowed one.

## E0 — target-distribution check (why a log_normalize arm is in the search)

The promoted `dr1_base_config` entry was validated on `config/v2`. The new
post-window/post-n(z) sets are much heavier-tailed than that. Share of total
standardized variance carried by the worst rows, train split:

| set | tracer | top 0.1% | top 1% | top 10% |
|---|---|---|---|---|
| `config/v2` (what `dr1_base_config` was tuned on) | LRG2 | 0.012 | 0.094 | 0.546 |
| `config/v5` | LRG2 | 0.225 | 0.526 | 0.735 |
| **`fourier/v2`** | **LRG2** | **0.216** | **0.530** | **0.734** |
| **`fourier/v2`** | **QSO** | **0.237** | **0.744** | **0.944** |

0.1% of rows carrying 22% of the variance is nowhere near the `base_omegak_w_wa`
pathology (99.95%), but it is ~18x more outlier-dominated than the data the
inherited schedule was chosen on. So `log_normalize` is **screened as an arm**
rather than assumed off. Both arms run the same capacity ladder.

## E1 — capacity ladder (screen, then faithful seed sweep)

Screen (1200 epochs, seed 42) ranked capacity strictly BACKWARDS in both arms —
the smallest rung won and error rose monotonically to 64/6/4. `program.md` warns
the screen mis-ranks near the noise floor, so this was treated as a direction to
search, not a result, and the faithful ladder was extended DOWNWARD.

`validate.py`, full 10000-epoch schedule, 3 seeds (42/7/123), LRG2:

| arch | params | RAW mean ± sd | SYMLOG mean ± sd |
|---|---:|---|---|
| 4/4/4 | 623 | 2.317e-02 ± 9.6e-04 | 1.758e-02 ± 4.0e-05 |
| **6/4/4** | **1317** | **2.148e-02 ± 1.2e-03** | **1.686e-02 ± 5.7e-04** |
| 8/4/4 | 2267 | 2.334e-02 ± 1.1e-03 | 1.763e-02 ± 6.7e-04 |
| 12/4/4 | 4935 | 2.439e-02 ± 3.5e-03 | 1.804e-02 ± 1.2e-03 |
| 16/4/4 | 8627 | 2.657e-02 ± 1.1e-03 | 1.943e-02 ± 5.5e-04 |
| 24/6/4 (incumbent) | 28539 | 3.181e-02 ± 6.6e-03 | 2.283e-02 ± 2.3e-03 |

The knee is at **6/4/4**, bracketed on both sides and reproduced independently in
both arms. `dr1_base_config`'s 24/6/4 is the WORST and least stable rung here.

## E2 — schedule probe (hypothesis REFUTED, keep the inherited schedule)

Best epochs landed at 500–4000, well short of the late deep minimum the
10-restart schedule is built around, which suggested most of it was wasted.
3-seed probe at 8/4/4:

| restarts | RAW | SYMLOG |
|---:|---|---|
| 1 | 2.635e-02 | 1.837e-02 |
| 3 | 2.342e-02 | 1.831e-02 |
| **10 (inherited)** | **2.334e-02** | **1.763e-02** |

10 restarts ties or wins in both arms. The early peak is real but is NOT a reason
to shorten the schedule. Nothing changed. The probe is entirely within
fourier/v2, so all three arms share a steps-per-epoch and the comparison is
clean.

Do NOT compare those epoch numbers to the config campaign's ~9000 without
converting: "epoch" is relative to dataset size, and the two differ 5x.
config/v4 is 40000 train samples at batch 256 = 157 batches/epoch, so its best
at ~9000 epochs is ~1.4M gradient steps; fourier/v2 is 8000 samples = 32
batches/epoch, so LRG2's best at 5904 is ~189k steps. In the unit that actually
measures optimisation work the fourier models converge in ~7x FEWER updates,
which is a stronger statement than "earlier in the schedule" -- and the raw
epoch-number comparison understates it while appearing to overstate it.

## E3 — arm decision in PHYSICAL units (reverses the config A/B)

The two arms' `test_mse` live in different target spaces and are NOT comparable,
so the decision used per-sample relative error — the same metric as the
2026-06-22 config A/B. `dev/arm_compare.py`, 6/4/4, 3 seeds, LRG2:

| target | arm | median | p90 | p99 | max |
|---|---|---|---|---|---|
| σ_DH/rd | raw | 6.12% | 193.6% | 20748% | 615693% |
| | **symlog** | **1.73%** | **4.24%** | **22.6%** | **141.5%** |
| σ_DM/rd | raw | 5.00% | 123.9% | 11057% | 187214% |
| | **symlog** | **1.91%** | **4.99%** | **20.4%** | **126.7%** |
| ρ_DH,DM | raw | 0.0011 | 0.0033 | 0.0239 | 0.2316 |
| | symlog | 0.0010 | 0.0026 | 0.0235 | 0.2623 |

RAW COLLAPSES here (median 6.1%, p90 194%) where it was excellent on config
(median 0.02%). Cause is E0's tail: σ_DH runs 0.51 median → 202 max across the
high-Om/low-hrdrag no-detection corner, and raw z-scoring spends its capacity
there. The 2026-06-22 finding was right for its data and simply does not
transfer — the arm follows the DATA's tail structure, not the space.

**Decision: `dr1_base_fourier` = 6/4/4, `log_normalize: true`, base LR schedule.**

## E4 — eval-side blocker found and fixed (NOT on this branch)

`--space fourier --windowed` writes labels to the `fourier/` quantity segment,
but `get_pipeline` knew only 'config'/'covar', and 'covar' calls `run_fisher`
with no window arguments (defaults OFF). Evaluating this model under 'covar'
would have reported a fake ~18–22% error. Added 'fourier' as its own quantity
carrying `windowed_cov=True` + `bao_fit_wmatrix` + `kmax_cov=0.30`. Verified by
re-computing REAL v2 rows through the eval path: max |ratio−1| = 0.000% for
'fourier' vs 20.2% for 'covar'. Same defaults-off trap as S106, eval side.

The fix is a `util.py` change — real production code, not sandbox work — so it
lives on its OWN branch off main, `fix/bao-eval-windowed-fourier` (commit
a40959e), and deliberately NOT here. This branch carries only the durable
autoresearch output that `program.md` calls for: the `bao/model_config.yaml`
entry and this log. The two are independent: training the promoted config needs
no util.py change (it runs `--skip-eval`); only EVALUATING the trained model
does, so merge the fix branch before running eval.py against a fourier
checkpoint.
## E5 — production training, all 6 tracers (promoted config)

`train.py --analysis bao --data-release dr1 --cosmo-model base --quantity fourier
--data-dir v2 --nn-model dr1_base_fourier --epochs 10000`, one process per
tracer. `--skip-eval`: train.py's auto-eval hardcodes n_samples=1000 and the live
WINDOWED ground truth costs ~9-25 s/sample single-process (2.5-7 h/tracer), so
eval is run separately. All 6 completed, no errors, all deployed to
`bao/models/dr1/base/fourier/v2/{TRACER}.pt`.

Per-sample relative error on the held-out test split (MAE/RMSE are
outlier-dominated on these targets and were NOT used):

| tracer | σ median | σ p90 | ρ median (abs) | best epoch |
|---|---|---|---|---|
| BGS | 0.490% | 1.86% | — | 9651 |
| LRG1 | 0.747% | 2.43% | 0.0006 | 9759 |
| LRG2 | 0.816% | 2.79–3.00% | 0.0010 | 5904 |
| LRG3_ELG1 | 1.224% | 3.72% | 0.0007 | 1922 |
| ELG2 | 0.827% | 2.68–3.65% | 0.0003 | 1339 |
| QSO | 0.488% | 1.63% | — | 5162 |

**Tracer transfer confirmed.** The search ran on LRG2 only, and one YAML key
serves all six, so the single-output tracers (BGS/QSO, `sigma_DV_over_rd`, the
heaviest-tailed of the six) were the transfer risk. They are in fact the MOST
accurate at 0.49%. 6/4/4 is not LRG2-specific.

Production beats the sandbox estimate (LRG2 0.82% vs arm_compare's 1.73%)
because `train.py` selects the checkpoint on its physical score
(`--select-metric phys`, the default), not on standardized MSE.

### Trap worth recording: rho is arctanh, NOT symlog

A first scoring pass reported ρ median abs error 0.14-0.17 — catastrophic, and
150x worse than arm_compare's 0.0010 for the same architecture. The model was
fine; the SCORING was wrong. `transform_emulator_targets_forward` (util.py:1164)
splits by target family:

  * `sigma_*` -> symlog, only when `log_normalize`
  * `rho_*`   -> **arctanh, ALWAYS, regardless of `log_normalize`**

Hand-rolling "the inverse of log_normalize" applies symlog's inverse to every
column and never applies tanh, which mangles ρ while leaving σ correct — so it
fails in a way that looks like a real model defect in one target only. Always
decode with `transform_emulator_targets_inverse`. Note `dev/arm_compare.py` has
the same hand-rolled inverse and so its ρ column does not match production
either; its σ columns (which drove the E3 arm decision) do.
## E6 — is the 21x smaller knee the TAILS, or just 5x less data?

`dr1_base_config`'s 24/6/4 was chosen on `config/v2` with **40 000** training
samples; this search ran on `fourier/v2` with **8 000**. A smaller optimal model
on 5x less data is an utterly standard result, so E1's attribution of the shrink
to tail structure was, on its own, unproven — two explanations fit.

Probe: the same ladder, same schedule, same raw arm, on `config/v2` SUBSAMPLED
to 8 000 train / 2 000 test (`config/v2_sub8k`), i.e. config data at fourier's
data volume. 3 seeds:

| arch | params | mean test_mse | sd |
|---|---:|---|---|
| 6/4/4 | 1317 | 9.399e-07 | 5.5e-08 |
| 12/4/4 | 4935 | 8.537e-07 | 2.3e-08 |
| **24/6/4** | **28539** | **7.886e-07** | 3.2e-09 |
| 48/6/4 | 112371 | 7.929e-07 | 6.6e-09 |

**Data volume is NOT the driver.** At identical sample count config still wants
24/6/4 — the same knee the full 40k campaign picked — with error DECREASING to
24/6/4 then flattening, the exact opposite of fourier/v2's monotone increase
from 6/4/4. The E1 attribution stands: the 21x difference is the label
distribution, not the row count.

Note the two datasets differ by ~26 000x in achievable MSE at the same size
(7.9e-07 config vs 2.1e-02 fourier), which is the same tail showing up as
learnability rather than as capacity.

**Consequence for data generation:** generating more windowed Fourier data would
NOT move the architecture choice — 6/4/4 does not become 24/6/4 with more rows.
It may still buy accuracy (untested here; this probe fixed size and varied
capacity, not the reverse), but the promoted entry is correct at any volume.

## E8 — re-derivation with the correct objective (2026-09-09). Both parameters UNCHANGED.

Two faults were found in how E1–E3 were measured, one of them discovered by the
sibling `config/v5` campaign:

1. **Wrong objective.** The E1 ladder and E2 probe ranked on `validate.py`'s
   standardized MSE. MSE on these targets is tail-dominated — the very reason
   `log_normalize` is on — so it ranks by tail fit rather than by the accuracy
   the forecast consumes.
2. **Wrong transform for rho.** `prepare.py` (and `dev/arm_compare.py`) symlog
   the `rho_` column; production applies `arctanh` to it unconditionally in BOTH
   arms. Invisible for `config/v2`, which had no rho column — but `fourier/v2`
   has one, so those models trained against a non-production objective.

Re-run with `dev/physical_v5.py`, which calls `util`'s transforms directly and
scores per-sample relative error in physical units. LRG2, 3 seeds (42/123/7),
full production schedule.

### Capacity — knee at 6/4/4, bracketed both sides (median relerr, Om[0.25,0.45))

| arch | params | σ_DH | σ_DM |
|---|---:|---|---|
| 4/4/4 | 623 | 1.515% | 1.764% |
| **6/4/4** | **1317** | **1.101%** | **1.127%** |
| 8/4/4 | 2267 | 1.343% | 2.222% |
| 12/4/4 | 4935 | 2.077% | 2.434% |

An independent single-seed check across 6/12/24/48 scored on physical error put
24/6/4 at 7.44% median vs 6/4/4's 2.68% — 2.8x worse — and found NO overfitting
at any capacity (train/test median ratio 1.0x even at 112k params on 8k rows).
So the MSE ladder's *direction* was right; only its objective was wrong.

### Arm — symlog, by 21x at the DESI band (6/4/4, σ_DH, 3 seeds)

| arm | median | Om[.25,.45) | p90 | max |
|---|---|---|---|---|
| raw | 6.29% | **23.27%** | 135.4% | 571972% |
| **log** | **1.37%** | **1.10%** | **4.2%** | **112%** |

E3 reached the same verdict with `arm_compare.py`; σ was decoded correctly there
and drove the decision, so the conclusion was never really at risk — but it now
rests on production transforms rather than on a tool with the rho defect.

**Outcome: 6/4/4 + `log_normalize: true` stands, unchanged.** The deployed
checkpoints were trained with exactly this config and are already validated
against live ground truth, so no retrain was run — it would reproduce
bit-identical files (`train.py` seeds deterministically; the LRG2 retrain
reproduced epoch 5904 and its phys score exactly). Only the promotion comment in
`bao/model_config.yaml` was updated, to cite this measurement rather than the
compromised MSE ladder.

**Cross-check.** `config/v5` (regenerated the same day as `fourier/v2`, tail
share 22.5%) reproduces the arm result independently: symlog 0.47% vs raw 3.30%
median. Two different observables, same tail structure, same verdict — which is
the strongest evidence yet that the arm follows the DATA, not the space.
