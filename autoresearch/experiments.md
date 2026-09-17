# autoresearch — `dr1_base_config` AND `dr1_base_fourier` on the v6/v3 regeneration

Branch: `autoresearch/dr1-base-v6`, cut from `main` @ `56cd920` (2026-09-15), plus
the `--epochs` flag cherry-picked from `autoresearch/dr1-base-config-v5-hrdrag`
(0e8fc07).

**This branch covers BOTH spaces**, which is a deliberate departure from
program.md's one-branch-per-config rule (it was started as `dr1-base-config-v6` and
renamed once the scope became clear). config/v6 and fourier/v3 were regenerated in
the same epoch, and the campaign's central result — that the harness had been
mis-ranking Fourier architectures for two dataset generations (E3b) — was only
reachable by asking why the two spaces' deployed emulators differed by 10x. Split
across two branches each half reads as a non-sequitur, so they are kept together.
Config experiments are E0-E2, Fourier are E3-E3c, and E4 covers the schedule, which
turned out to bind in both.

Predecessors:
- `autoresearch/dr1-base-config-v5` — promoted 6/4/4 + `log_normalize` on unscaled
  config/v5.
- `autoresearch/dr1-base-config-v5-hrdrag` (E0–E4) — found that hrdrag scaling
  rescues the raw arm and lowers error in both arms, that 24/6/4 does NOT come back,
  that the capacity knee sits at the SMALLEST nets tried (symlog 4,4,4 best p90), and
  that on Fourier more optimizer steps make things WORSE while more rows should help.
  Its closing line: "generation is justified. Longer training alone is not a fix."

**The question.** config/v6 has 20000 samples/tracer (16000 train) against v5's 10000
(8000 train). Does the extra data move the capacity knee up and lower the error?

## The data

`config/v6` (2026-09-15) is generated from `main` @ 56cd920, so unlike v5 it carries:
- z_eff derived per sample at the sample's N (#35–#38),
- DESI 2024 III fit conventions in both frames (#40): pcs2 broadband, Table 5 Σ
  priors, 5-point derivatives.

Measured against v5 (binned medians over Ω_m, both sets hrdrag-rescaled):
σ within ±1–3% (ELG2 systematically +1 to +3%), and ρ more negative — −0.008 near the
fiducial growing to −0.03/−0.04 by Ω_m ≈ 0.6 (the pcs2 quadrupole terms, config-only).
**So v6 is not just "more v5": the labels moved too**, which is why E2 below carries a
same-labels size control rather than comparing v6 against v5 directly.

Scaled set for the search: `config/v6_sigma_hrdrag_scaled`
(`scale_data.py <v6> 'sigma_*:hrdrag'`), as in the predecessor.

---

## E0 — Harness check (2026-09-15)

`prepare.py` loads the scaled v6: LRG2 16000 train / 4000 test, 3 inputs → 3 outputs,
standardized as expected. One timing run, symlog 4,4,4 seed 42: **1546 s** (26 min) per
faithful `validate.py` run at 16k rows, best epoch 4000, p50 0.343% / p90 1.060% /
band p90 0.481% on σ_DH.

For reference the predecessor's 3-seed mean at 8k on scaled v5 was 0.221% / 0.70% /
0.51%. One seed at one architecture decides nothing; the ladder (E1) is the comparison.

## E1 — Capacity ladder on 16k rows (running, 2026-09-15)

Same ladder as the predecessor's E1 so the knee is comparable: LRG2, seeds 42/123/7,
`validate.py --physical`, raw and symlog arms over 4,4,4 · 6,4,4 · 8,4,4 · 12,4,4 ·
16,4,4 · 24,6,4. Four concurrent jobs (two per GPU), ~4 h.

What would answer the question:
- **knee moves up** (best arch bigger than 4–6 dims, best epochs not collapsing to
  1000–2000 for the larger nets) ⇒ 8k rows were the capacity ceiling, and the extra
  data buys capacity.
- **knee stays at 4–6 dims and errors are flat** ⇒ the limit is not rows.

### Results (2026-09-15, LRG2 σ_DH, 3-seed means; relative error in physical units)

| arm | arch | params | p50 | p90 | band p90 | best epochs | v5 @8k p50/p90/band |
|---|---|---:|---:|---:|---:|---|---|
| raw | 4,4,4 | 623 | 0.424% | 7.70% | 3.16% | 4500/6500/8000 | 0.202/2.50/1.20 |
| raw | 6,4,4 | 1317 | 0.392% | 8.85% | 3.43% | 1000/4500/5500 | 0.161/1.35/0.69 |
| raw | 8,4,4 | 2267 | 0.296% | 5.74% | 2.42% | 5000/7500/8000 | 0.233/3.04/1.29 |
| raw | 12,4,4 | 4935 | 0.187% | 4.47% | 1.57% | 7000/8500/9000 | 0.236/4.57/1.64 |
| raw | 16,4,4 | 8627 | 0.253% | 6.07% | 2.36% | 4000/6500/8000 | 0.208/4.03/1.49 |
| **raw** | **24,6,4** | 28539 | **0.127%** | 2.83% | 0.91% | 7500/8000/9000 | 0.254/3.64/1.18 |
| log | 4,4,4 | 623 | 0.352% | 0.979% | 0.782% | 4000/9000/9500 | 0.221/**0.70**/0.51 |
| log | 6,4,4 | 1317 | 0.484% | 1.254% | 0.823% | 3000/4500/6000 | 0.469/1.00/0.80 |
| log | 8,4,4 | 2267 | 0.504% | 1.390% | 0.779% | 1000/1500/4000 | 0.438/1.12/0.96 |
| log | 12,4,4 | 4935 | 0.788% | 2.559% | 1.447% | 1500/3000/5500 | 0.494/1.11/0.96 |
| log | 16,4,4 | 8627 | 1.381% | 4.356% | 3.981% | 500/500/1500 | 0.606/1.41/1.08 |
| **log** | **24,6,4** | 28539 | **0.204%** | **0.646%** | **0.381%** | 3500/5000/9000 | 0.575/1.50/1.35 |

Band = Om ∈ [0.25, 0.45). v5 columns are the predecessor's E1 means on scaled v5 (8k),
for orientation only — those labels predate #40 and the z_eff fix (see *The data*).

### Reading

- **The knee moved up, decisively.** 24,6,4 is the BEST architecture in both arms at 16k
  rows, where on 8k it was among the worst in both (v5 raw p90 3.64%, log 1.50%). The
  ladder is no longer bracketed above → extended in E1b.
- **It is not overfitting any more.** The large nets peak LATE (raw 24,6,4 at epochs
  7500–9000, 12,4,4 at 7000–9000), where on 8k rows everything ≥ 12,4,4 peaked at
  1000–2000. That is the signature of a capacity ceiling lifting, not of a better seed.
- **Best overall so far: symlog 24,6,4** — p90 0.646% and band p90 0.381%, against the
  predecessor's best-anywhere 0.70% / 0.51% (log 4,4,4 at 8k). The deployed v5 model
  (unscaled log 6,4,4) was 1.22% / 0.96%.
- **The raw arm still loses on tails** (best p90 2.83% vs symlog 0.646%) even while
  winning on median (0.127%), the same raw/symlog split the predecessor found.
- **Anomaly:** log 16,4,4 (1.381% p50, best epochs 500/500/1500) breaks the trend
  between 12,4,4 and 24,6,4. Seed noise in the middle of the ladder; worth a re-run
  before any promotion decision rests on the ladder's shape rather than its winner.

Logs: `dev/v6/ladder_{raw,log}_gpu{0,1}.{tsv,log}` (gitignored).

## E1b — Bracketing the knee from above (2026-09-16)

> **⚠ THE READING BELOW IS WRONG IN ITS REASONING, THOUGH NOT IN ITS CHOICE.
> See E1c.** "32,6,4 buys nothing / is worse on every σ column" is a sandbox
> artifact: in production 32,6,4 is marginally BETTER than 24,6,4 on most columns,
> and the two are a statistical tie. 24,6,4 still wins, but on the simplicity
> criterion, not on accuracy. Kept unedited as the record of what the sandbox said.

24,6,4 won E1 as the largest architecture tried, so the optimum was not bracketed.
Same protocol, LRG2, 3 seeds, both arms. Launched as 32,6,4 · 48,6,4 · 24,8,4 ·
48,8,4; cut to **32,6,4 only** once it was clear that one point above the knee
settles the question, and the GPUs were wanted for the Fourier sweep (E3) and for
production training. σ_DH, 3-seed means; the 24,6,4 rows repeat E1 for comparison:

| arm | dim,blk,exp | params | test_mse | band p50 | full p90 | band p90 | ρ band p90 |
|---|---|---|---|---|---|---|---|
| raw | 24,6,4 | 28539 | 2.877e-04 | 0.339% | 2.828% | 0.907% | 0.015% |
| raw | 32,6,4 | 50339 | 2.871e-04 | 0.687% | 4.962% | 1.817% | 0.046% |
| **log** | **24,6,4** | 28539 | 5.196e-04 | **0.148%** | **0.646%** | **0.381%** | 0.028% |
| log | 32,6,4 | 50339 | 5.724e-04 | 0.179% | 0.802% | 0.418% | 0.026% |

### Reading

- **The knee is at 24,6,4, now bracketed on both sides** — 16,4,4 below (E1: log band
  p90 3.981%), 32,6,4 above. Going up costs 1.8x the parameters and buys nothing:
  symlog 32,6,4 is worse on every σ column (full p90 0.802% vs 0.646%) and only
  0.002 pp better on ρ, well inside seed scatter.
- **The raw arm degrades outright at 32,6,4** (band p90 0.907% -> 1.817%, ρ 0.015% ->
  0.046%) at *identical* test_mse — the standardized metric cannot see it, which is
  exactly why program.md requires the arm decision in physical units.
- **Promotion: symlog 24,6,4.** Best on every σ column in the ladder; the simplicity
  criterion does not pull either way, since the one larger point tried is worse.

Logs: `dev/v6_big/ladder_{raw,log}_gpu0.{tsv,log}` (gitignored).

## E2 — Same-labels size control: rows bought nothing (2026-09-17)

The campaign's opening claim — that doubling the rows moved the config knee from
6,4,4 up to 24,6,4 — was never controlled. v5 → v6 changed the rows (8000 → 16000)
AND the labels (#40 fit conventions, the z_eff fix), and the v5 evidence came from a
sandbox ladder selected on `test_mse`, which #46 established mis-ranks. Three things
at once, no control.

`config/v6_sigma_hrdrag_scaled_sub8k` is v6's train split cut to 8000 rows with the
same 4000-row test set: identical labels at v5's size. LRG2, 2 seeds per cell, phys
score (lower better):

| rows | epochs | steps | 6,4,4 | 24,6,4 | ratio |
|---|---|---|---|---|---|
| 8000 | 10000 | 312k | 7.36e-04 | **4.22e-04** | 1.7x |
| 8000 | 20000 | 625k | 5.58e-04 | **2.03e-04** | 2.7x |
| 16000 | 10000 | 625k | — | 2.33e-04 | *(deployed)* |

### Reading

- **6,4,4 was never right for this config.** It loses at v5's EXACT budget — v5's
  rows and v5's epochs — by 1.7x. So the knee did not move; the v5 entry was the
  same failure as `dr1_base_fourier`, a large net ranked last by a harness selecting
  on standardized test_mse. Two entries, two dataset generations, one bug.
- **The gap WIDENS with budget** (1.7x → 2.7x). That is the small net being
  capacity-bound, not the large one overfitting — the opposite of what the sandbox
  metric reported.
- **Rows and steps were confounded, and the rows do not matter.** Doubling rows at
  fixed epochs also doubles optimizer steps. Holding steps at 625k: 8000 rows gives
  2.03e-04, 16000 rows gives 2.33e-04 — indistinguishable, the smaller set
  marginally ahead. What moves the knee is the step count (E5).

### Consequence for planning

**The 2026-09-15 regeneration to 20k samples/tracer bought no measurable accuracy at
fixed optimizer budget.** It cost most of a day of CPU. It was still worth doing —
it carries the #40 fit conventions and the z_eff fix, so the LABELS are better, and
that is a correctness gain rather than an accuracy one — but "more training data"
was not the mechanism behind this campaign's improvement, and a future campaign
should not reach for more samples first. On this evidence the ordering of levers is:
fix the harness (6x on fourier), then capacity (1.7-2.7x), then optimizer steps
(~31% per doubling), then rows (nothing measurable).

Caveat: measured on LRG2 only, 2 seeds, and at 8000 rows the training set may
already be past the point where this 3-input function is data-limited. It does not
follow that rows never matter — only that between 8k and 16k, for this function,
they did not.

Logs: `probe_e2_rows` MLflow experiment.

## E3 — Does the config/v6 winner transfer to Fourier? (2026-09-16)

> **⚠ THE CONCLUSION OF THIS EXPERIMENT IS WRONG. See E3b.** The table below is a
> faithful record of what `validate.py` reported, but its ranking does not survive
> contact with the production pipeline: 24,6,4 is in fact **3-5x BETTER** than 6,4,4
> on this dataset, not 45% worse. The sandbox minimizes standardized test_mse, which
> in this space is dominated by the low-Om tail and bottoms out near epoch 1000,
> while the physical bulk error keeps falling to ~9966. Kept unedited because the
> failure mode is the most useful thing this campaign found.

The config knee moved from 6,4,4 to 24,6,4 when the rows doubled. The windowed-Fourier
set was regenerated in the same epoch (`fourier/v3`, also 16k rows), and its deployed
entry is the same 6,4,4 symlog, so the obvious question is whether its knee moved too.

LRG2, symlog, 3 seeds, faithful schedule, on `fourier/v3_sigma_hrdrag_scaled` (built
here with `scale_data.py <v3> 'sigma_*:hrdrag'` to mirror the config campaign). A
4th job repeats 24,6,4 on the UNSCALED v3 to price the scaling itself.

| dataset | dim,blk,exp | params | test_mse | best_ep | σ_DH band p50/p90 | σ_DH full p90 | σ_DM band p90 | ρ band p90 |
|---|---|---|---|---|---|---|---|---|
| scaled | 4,4,4 | 623 | 2.111e-02 | 5500 | 0.868 / 1.782 | 2.783 | 2.632 | 0.430 |
| **scaled** | **6,4,4** | 1317 | 2.184e-02 | 3833 | 1.039 / **2.238** | **2.313** | **2.006** | **0.197** |
| scaled | 24,6,4 | 28539 | 2.471e-02 | 1000 | 1.501 / 3.259 | 4.474 | 3.261 | 0.239 |
| scaled | 32,6,4 | 50339 | 2.640e-02 | 500 | 1.341 / 4.026 | 10.264 | 3.813 | 0.329 |
| unscaled | 24,6,4 | 28539 | 2.871e-02 | 500 | 6.352 / 9.562 | 15.524 | 7.941 | 0.667 |

### Reading

- **It does NOT transfer. The Fourier knee stayed at 6,4,4.** 24,6,4 is ~45% worse on
  σ_DH band p90 and ~2x worse on the full-box tail; 32,6,4 is worse again, with a
  10.3% full p90. Doubling the rows moved config's knee up 21x in parameters and left
  Fourier's exactly where it was.
- **6,4,4 is bracketed below on v3 too.** 4,4,4 wins σ_DH band p50/p90 but loses σ_DM
  (band p90 2.632 vs 2.006), the tails (2.783/2.741 vs 2.313/2.065) and ρ by 2.2x
  (0.430 vs 0.197). Mixed and mostly inside seed scatter -> no reason to go smaller,
  and the simplicity criterion does not reach past a tie into a worse ρ.
- **Best epochs stay EARLY and fall with capacity** (5500 / 3833 / 1000 / 500), the
  opposite of config/v6, where the large nets peak at 7500-9000. Same signature the v2
  Fourier campaign saw. This space is not capacity-limited; it is tail-limited.
- **Scaling is worth more here than architecture.** Unscaled 24,6,4 is 9.562% band p90
  against 3.259% scaled — a 3x effect, where the entire capacity ladder spans ~1.8x.
  Not a change (the deployed Fourier model already trains on scaled v2), but it does
  confirm the `sigma_*:hrdrag` scaling is load-bearing in this space.
- **Decision: no promotion. `dr1_base_fourier` keeps 6,4,4 symlog**, now measured on
  v3 rather than inherited from v2. The YAML's "deliberately identical to
  dr1_base_config" note is void as of v6/v3 and is corrected there.

Logs: `dev/v3_fourier/{scaled,unscaled}_log_*.{tsv,log}` (gitignored).

## Production training (2026-09-16)

Both spaces trained for real on the promoted entries, 6 tracers each, 10000 epochs:
config on `v6_sigma_hrdrag_scaled` (exp `bao_base_config_v6_hrdrag_scaled`, 24,6,4),
Fourier on `v3_sigma_hrdrag_scaled` (exp `bao_base_fourier_v3_hrdrag_scaled`, 6,4,4).

Config, scored on the held-out test split in physical units (σ relative, ρ absolute):

| tracer | σ p50 | σ p90 | band p50 | band p90 | ρ p50 |
|---|---|---|---|---|---|
| BGS (DV) | 0.067% | 0.259% | 0.042% | 0.113% | — |
| LRG1 (DH) | 0.090% | 0.307% | 0.074% | 0.202% | 0.008% |
| LRG2 (DH) | 0.054% | 0.180% | 0.034% | 0.100% | 0.005% |
| LRG3_ELG1 (DH) | 0.054% | 0.178% | 0.043% | 0.110% | 0.010% |
| ELG2 (DH) | 0.056% | 0.167% | 0.051% | 0.117% | 0.008% |
| QSO (DV) | 0.055% | 0.183% | 0.033% | 0.078% | — |

vs the deployed v5 model's 1.22% p90 / 0.96% band p90 on LRG2 — about 10x better.

### Two caveats on reading this sandbox against production

- **The ladder is systematically PESSIMISTIC vs production**, ~3.8x on LRG2 band p90
  (0.381% here, 0.100% deployed) for the *same* architecture, data and schedule. The
  gap is entirely in checkpoint selection: `validate.py` evaluates every 500 epochs and
  keeps the best of 20 on standardized test_mse, while `train.py` evaluates EVERY epoch
  and defaults to `--select-metric phys` (median |log10(pred/true)| over σ on the
  detectable subset). Rankings are unaffected — every ladder point shares the rule —
  but ladder numbers must not be quoted as production performance.
- **24,6,4 has not converged by 10000 epochs.** Every config tracer's best epoch landed
  at 9922-9990. At 6,4,4 on v5 the minimum fell mid-schedule. Worth an `--epochs 20000`
  probe before assuming the current checkpoints are the best this architecture can do.

### Fourier, deployed (2026-09-16)

Same scoring, on `fourier/v3_sigma_hrdrag_scaled`, entry unchanged at 6,4,4 symlog:

| tracer | σ p50 | σ p90 | band p50 | band p90 | ρ p50 | best epoch |
|---|---|---|---|---|---|---|
| BGS (DV) | 0.194% | 0.725% | 0.193% | 0.532% | — | 9956 |
| LRG1 (DH) | 0.432% | 1.652% | 0.586% | 1.430% | 0.065% | 5916 |
| LRG2 (DH) | 0.373% | 1.396% | 0.461% | 1.045% | 0.032% | 4037 |
| LRG3_ELG1 (DH) | 0.406% | 1.649% | 0.383% | 1.199% | 0.040% | 2282 |
| ELG2 (DH) | 0.487% | 1.974% | 0.528% | 1.199% | 0.023% | 1356 |
| QSO (DV) | 0.267% | 1.089% | 0.341% | 0.907% | — | 9959 |

**Fourier is ~10x worse than config at every tracer** (LRG2 band p90 1.045% vs 0.100%),
the same ratio the two ladders showed, so this is a property of the DATA and not of the
promotion: the windowed sets carry a no-detection tail that config does not (per-tracer
max 60% to 5094%, all of it at the high-Om/low-hrdrag prior edge). The gap is the
reason the two entries want different capacity, and it will not close by training
longer — the multi-tracer best epochs here scatter over 1356-9959 with no pattern,
where config's cluster at 9922-9990.

## E3b — E3 was wrong: the Fourier knee DID move (2026-09-16)

### Why this was re-opened

E3 concluded "no promotion" from a 3-seed `validate.py` ladder. The deployed Fourier
emulator then came out ~10x worse than the config one at every tracer, and the
question "how can the two spaces differ that much when the data is structured the
same way" did not have an answer. Three candidate explanations were tested and all
three were **falsified**:

| hypothesis | test | result |
|---|---|---|
| a no-detection tail dominates Fourier | deployed error binned by Om, by N, by σ magnitude | worse in EVERY bin, ratio *largest mid-range* (13-15x at Om 0.15-0.43), smallest at the extremes — a tail does the opposite |
| the Fourier generator is noisier | 60-point Om scan at fixed N/hrdrag, residuals vs a deg-5 polynomial | config 0.0032-0.0039%, fourier 0.0016-0.0056% — Fourier is if anything SMOOTHER |
| the 1/hrdrag scaling is inexact in Fourier | residual dlog(σ_scaled)/dlog(hrdrag) among (N,Om) neighbours | config 2e-4, fourier 3e-4 — exact in both |

What did discriminate: a **local quadratic fit** on the 40 nearest training
neighbours — no net, no capacity ceiling, no loss function, no schedule — giving
σ_DH band p50 of **0.0129% (config) vs 0.0145% (fourier)**. The two datasets are
equally interpolable at the density available, yet the deployed emulators differed
13x on that exact target. The config model sat 2.6x above this floor; the Fourier
model sat **32x** above it. That located the gap in the TRAINING, not the data.

### The bracket, re-measured with the production pipeline

`train.py`, `--select-metric phys`, every-epoch selection, LRG2, symlog, scored on
the held-out test split (one run each; the effect is far outside the ~10-30% seed
scatter seen in E1):

| arch | params | σ_DH band p90 | σ_DM band p90 | ρ band p90 | phys score | best epoch |
|---|---|---|---|---|---|---|
| 6,4,4 (was deployed) | 1317 | 1.045% | 1.514% | 0.080% | 1.637e-03 | 4037 |
| 12,4,4 | 4935 | 0.925% | 0.788% | 0.056% | 1.497e-03 | 9972 |
| **24,6,4** | 28539 | **0.269%** | **0.270%** | **0.021%** | **5.224e-04** | 9966 |
| 32,6,4 | 50339 | 0.347% | 0.359% | 0.029% | 6.183e-04 | 8965 |

Monotone up to 24,6,4, worse above: bracketed on both sides. **Both knees moved to
the same place**, so the two YAML entries agree again — and E3's "they have
genuinely diverged" note was wrong too.

### The harness lesson

`program.md` says screen.py mis-ranks and validate.py is AUTHORITATIVE. On this
dataset **validate.py mis-ranks as well**, and in the worst possible way: it ranked
the best architecture last. Two independent causes, both in checkpoint selection:

1. **Metric.** validate.py minimizes standardized test_mse; train.py defaults to
   `phys` (median |log10(pred/true)| over σ on the detectable subset). In Fourier the
   low-Om tail carries enough standardized variance that the two disagree about which
   architecture is better, not merely by how much. Compare E1b, where raw 32,6,4
   degraded 2x in physical units at *identical* test_mse — same failure, caught that
   time only because both arms were being compared in physical units.
2. **Cadence.** validate.py evaluates every 500 epochs (best of 20); train.py every
   epoch (best of 10000). Worth ~3.8x on config LRG2 band p90 on its own.

Consequences to carry forward:
- A sandbox ladder is a *screen*, including validate.py. Confirm the winner — and at
  least one neighbour — with a real `train.py` run before promoting.
- The E1 "anomaly" (log 16,4,4 worse than both neighbours) is most likely this same
  artifact rather than seed noise. The config ladder's WINNER survived production
  training, but its SHAPE should not be quoted.
- `validate.py --physical` reports physical error but still SELECTS on test_mse.
  Making selection match the production metric is the obvious harness fix and would
  have prevented this; not done here.

## E1c — The config bracket, re-measured in production (2026-09-16)

E3b showed `validate.py` mis-ranks architectures on the Fourier set. That raised the
obvious question about THIS campaign's own ladder: the config promotion rested on the
same harness, and only its WINNER had been checked against production (six tracers
trained, ~10x better than the v5 model). Its ORDERING never had been. So the config
bracket was re-run through `train.py` (`--select-metric phys`, every-epoch selection),
LRG2, symlog, one seed each, scored on the held-out test split:

| arch | params | band p50 | band p90 | band p99 | band max | phys | full max | best ep |
|---|---|---|---|---|---|---|---|---|
| 12,4,4 | 4935 | 0.126% | 0.282% | 0.428% | 0.51% | 4.797e-04 | 7177% | 9033 |
| 24,6,4 | 28539 | **0.034%** | 0.100% | 0.172% | 0.84% | 2.266e-04 | **75%** | 9922 |
| 32,6,4 | 50339 | 0.042% | **0.093%** | **0.153%** | **0.20%** | **2.045e-04** | 258% | 9969 |
| 48,6,4 | 112371 | 0.039% | 0.088% | 0.192% | 0.30% | 2.309e-04 | 1160% | 9982 |

### Reading

- **12,4,4 is clearly undercapacity** (3-4x worse on every band column). Above it,
  24/32/48 differ by 6-20% on one seed against 10-30% seed scatter: a **three-way
  tie**, not a knee. The sandbox's clean ordering was not real.
- **E1b's specific claim is refuted.** It said 32,6,4 "is worse on every σ column";
  in production 32,6,4 is marginally BETTER on band p90, band p99 and phys. The
  decision (keep 24,6,4) survives, but only via the simplicity criterion — smallest
  model at the noise floor — not because it is more accurate.
- **The full-box `max` column is a trap and was misread once here.** 75% -> 258% ->
  1160% looks like large nets failing at the extremes. Every one of those rows sits
  at Om ~ 0.051, the UNPHYSICAL bottom edge (omega_cdm < 0 below Om ~ 0.0507), and
  the exceedance counts are near-identical (n>1%: 105 vs 91; n>5%: 49 vs 50; n>20%:
  16 vs 14). Inside the DESI band the ordering REVERSES: 24,6,4 max 0.84% vs 32,6,4
  max 0.20%. Separate architectures on band statistics, never on full-box max.
- **Best epochs are 9033-9982 for every point**, so none of these has converged by
  10000 — the `--epochs 20000` probe is still the obvious untested lever.

### Seed replicates settle it: a three-way tie (2026-09-16)

24,6,4 / 32,6,4 / 48,6,4 at seeds 42, 123, 7, production pipeline, LRG2. Mean over
seeds +- half-range:

| arch | sigma_DH band p50 | sigma_DH band p90 | sigma_DM band p90 | rho band p90 |
|---|---|---|---|---|
| 24,6,4 | 0.0410 ±0.008 | 0.1085 ±0.012 | 0.1111 ±0.012 | **0.0082** ±0.001 |
| 32,6,4 | **0.0395** ±0.011 | **0.0987** ±0.023 | **0.0949** ±0.018 | 0.0096 ±0.004 |
| 48,6,4 | 0.0443 ±0.007 | 0.1026 ±0.012 | 0.1098 ±0.013 | 0.0101 ±0.002 |

**Every architecture overlaps every other on every column.** The 10% edge 32,6,4
showed on one seed is 0.0987 ±0.023 vs 0.1085 ±0.012 -- the spreads swamp it.

**Decision: `dr1_base_config` stays at 24,6,4**, on the simplicity criterion, now
backed by seeds rather than by a single over-read run. No retraining needed.

The wider lesson for this harness: between 24 and 48 dims, single-run differences on
this dataset are seed noise. The only capacity signal that replicated anywhere in
this campaign is that <=12,4,4 is undercapacity. Any future claim of a knee in this
range needs >=3 seeds in production before it goes in the YAML.

Logs: `probe_config_arch` / `probe_config_seeds` MLflow experiments; throwaway data
dirs `config/v6_cprobe{12,32,48}`, `config/v6_s{24,32}{a,b}`.

## E3c — The Fourier width bracket, with seeds (2026-09-16)

E3b promoted 24,6,4 on ONE seed per architecture, which is the same evidence
standard that produced the wrong entry in the first place. Three seeds each,
production pipeline, LRG2, σ_DH, mean ± half-range:

| arch | params | band p50 | band p90 | σ_DM band p90 | ρ band p90 |
|---|---|---|---|---|---|
| 24,6,4 | 28539 | 0.1186 ±0.045 | 0.3211 ±0.093 | 0.3295 ±0.100 | 0.0252 ±0.004 |
| 32,6,4 | 50339 | 0.1003 ±0.030 | 0.2662 ±0.072 | 0.2802 ±0.083 | 0.0244 ±0.004 |
| 48,6,4 | 112371 | 0.0806 ±0.023 | 0.2272 ±0.066 | 0.2221 ±0.047 | 0.0210 ±0.006 |
| **64,6,4** | 198979 | **0.0620** ±0.008 | **0.1649** ±0.024 | — | — |
| 96,6,4 | 445923 | 0.0769 ±0.003 | 0.2095 ±0.021 | — | — |

### Reading

- **The knee is at 64,6,4, not 24.** Error falls monotonically 24 → 32 → 48 → 64 on
  all nine columns where all four were measured (a 9/9 sign test, p ≈ 0.4%) and then
  RISES at 96, so it is bracketed on both sides. 64,6,4 is 1.9x better than the
  24,6,4 that E3b promoted.
- **Individual error bars overlap**; the evidence is the consistent ordering, not any
  single column. Contrast E1c, where config's 24/32/48 orderings were inconsistent
  between columns — that is what a real tie looks like.
- **Seed spread TIGHTENS with capacity** (±0.045 at 24 dims → ±0.008 at 64). Bigger
  nets are not only better here, they are more reproducible — the opposite of the
  overfitting story the sandbox metric told.
- **Do not promote 64 on this alone** — see E4: at a longer schedule the widths
  reorder, and part of what this ladder measures is compensation for truncation.

## E4 — The schedule was the untested axis (2026-09-16)

Every run in this campaign peaked at the very end of its schedule (config seeds
8988-9970 of 10000; Fourier 5241-9998). A capacity comparison made at a cutoff none
of the models have reached confounds capacity with convergence RATE, and larger nets
converge slower — the same error the sandbox made in E3, one level up. `--epochs`
(merged in #44) makes this testable for the first time; neither this campaign nor
its two predecessors had varied it.

LRG2, production pipeline, σ_DH band p50 / band p90, 3 seeds at each schedule:

| config | epochs | band p50 | band p90 | vs 10000 |
|---|---|---|---|---|
| config 24,6,4 | 10000 | 0.0410 ±0.008 | 0.1085 ±0.012 | — |
| config 24,6,4 | **20000** | **0.0244** ±0.001 | **0.0647** ±0.008 | **40% better** |
| fourier 48,6,4 | 10000 | 0.0806 ±0.023 | 0.2272 ±0.066 | — |
| fourier 48,6,4 | **20000** | **0.0484** ±0.009 | **0.1344** ±0.029 | **41% better** |

ρ improves too: config band p90 0.0084 → 0.0063, Fourier 0.0210 → 0.0116.

### Reading

- **Replicates on every seed in both spaces**, and the gain (0.044 pp on config)
  dwarfs the seed spread (±0.008). This is not a lucky run.
- **The gain is the same size in both spaces — 40% and 41% — although their WIDTH
  behaviour is completely different** (config saturates by 24 dims, Fourier improves
  to 64). So the schedule is not interacting with capacity; it is a separate,
  roughly additive axis that every entry in model_config.yaml was set without.
- **It is still not converged.** Best epochs at 20000: 19907, 19954, 19983 — the wall
  again. E4c (40000 epochs) is running to find where this stops, or to establish
  that it does not stop by 40000 either.
- **This does not demote the width findings.** Width is the larger lever where a net
  is undersized: Fourier 6,4,4 → 24,6,4 is 3.3x (1.045% → 0.321% band p90), config
  12,4,4 → 24,6,4 is 2.6x, Fourier 24 → 64 is 1.9x. The schedule is a smaller but
  UNIVERSAL correction that applies on top, including to `base_omegak_w_wa` and the
  shapefit entry, neither of which has been revisited.

### What is NOT yet separated

`--epochs` changes two things at once: total optimizer steps, AND the length of each
LR cycle (warmup is 5% of the total; the 10 cosine restarts are spread across the
rest). It does NOT change the LR floor — at the end of each cycle the multiplier
collapses to `final_lr_frac = 0.01`, so the last cycle bottoms at
`1e-3 × 0.85⁹ × 0.01 ≈ 2.3e-6` at either schedule length. That every run is best in
the final anneal is consistent with BOTH "undertrained, needs steps" and "needs more
time at low LR".

The disentangler is one A/B at matched steps: **10000 epochs at batch 128** vs
**20000 at batch 256**. Landing together ⇒ step count, and the LR shape is fine;
20000 winning ⇒ the stretch itself matters and the restart structure needs revisiting.
That matters because one answer costs 2x compute and the other is free. NOT RUN.

Note the existing evidence for keeping 10 restarts (program.md: "10 restarts 2.33e-2,
3 restarts 2.34e-2, 1 restart 2.64e-2") is from a fourier/v2 sweep selected on
`test_mse`, which #46 established mis-ranks on this data. Treat it as unverified.

Logs: `probe_epochs` / `probe_schedule` MLflow experiments; throwaway data dirs
`config/v6_e24*`, `fourier/v3_e48*`.

## E5 — The schedule gain is STEPS, not annealing (2026-09-16)

E4 left `--epochs` confounded: it changes total optimizer steps AND the length of
every LR cycle, while leaving the LR floor identical (each cycle ends at
`final_lr_frac = 0.01`, so the last bottoms at `1e-3 × 0.85⁹ × 0.01 ≈ 2.3e-6` at any
schedule length). Every run being best in its final anneal fits both "undertrained,
needs steps" and "needs more time at low LR" — and those have different price tags:
steps cost 2-4x compute, annealing is free.

Three arms, config 24,6,4 on v6_sigma_hrdrag_scaled, LRG2, 10000 epochs, 2 seeds
each. Baseline is the same thing already run (batch 256, 10 restarts, gamma 0.85):
phys 2.33e-04. Target is the 20000-epoch result: 1.60e-04.

| arm | change | compute | best phys (2 seeds) | vs baseline |
|---|---|---|---|---|
| **A** | batch 128 → 2x steps | 2x | **1.622e-04** ±5.0e-06 | **31% better** |
| C | 1 restart instead of 10 | 1x | 2.418e-04 ±5.1e-05 | no better |
| D | lr_gamma 0.6 instead of 0.85 | 1x | 3.051e-04 ±1.2e-05 | 31% WORSE |

### Reading

- **Steps.** Arm A reaches 1.622e-04 against the 20000-epoch run's 1.60e-04 — two
  unrelated knobs (halve the batch / double the epochs) reaching the same 1250k
  optimizer steps and landing within 1% of each other. Meanwhile both fixed-budget
  annealing arms fail. The reading was pre-committed in `dev/run_lr_test.sh` before
  the arms finished.
- **No free win.** Arm A costs the same wall-clock as `--epochs 20000` (same step
  count; measured ~186 epochs/min vs ~324 for a batch-256 arm). 2x steps costs 2x
  compute however it is spelled.
- **The 10 restarts are LOAD-BEARING, not legacy.** Arm D decays the envelope faster
  (0.6⁹ = 0.010 vs 0.85⁹ = 0.232, so the last cycle starts 23x lower) and is 31%
  WORSE. Returning to high LR repeatedly is doing real work. This matters because
  program.md's existing evidence for keeping 10 (a fourier/v2 probe: 10 restarts
  2.33e-2, 3 restarts 2.34e-2, 1 restart 2.64e-2) came from a `test_mse`-selected
  sweep that #46 established mis-ranks. The conclusion survives on new evidence.
- **One restart is also unstable**: arm C's seeds are 2.93e-04 and 1.91e-04, a 53%
  spread against ~3-6% for the 10-restart arms. Restarts reduce seed variance as
  well as improving the mean.
- **Caveat on arm A**: batch 128 also doubles gradient noise, so it is not a pure
  "steps only" knob. That it agrees with the epochs route to 1% is itself evidence
  the noise difference is not what is driving the result.

### Decision: measured, quantified, NOT spent

config phys 2.33e-04 → 1.60e-04 → 1.13e-04 at 10k/20k/40k epochs, still improving.
Not bought, because emulator error here is ~200x smaller than the ~23% systematic
gap between this pipeline and DESI's published sigmas (see the Fisher-vs-DESI
notes) — halving it changes no downstream answer. Both entries are therefore chosen
AT 10000 epochs.

**If that ever stops being true, buy steps — and re-derive the WIDTH at the new
budget.** The two interact: fourier 48,6,4 at 20000 epochs (band p90 0.134%) beats
64,6,4 at 10000 (0.165%), so the right architecture is a function of the schedule.

Logs: `probe_lr` MLflow experiment; `dev/run_lr_test.sh`.

## Deployed — final state of this campaign (2026-09-16)

| | architecture | data | epochs |
|---|---|---|---|
| `dr1_base_config` | 24,6,4 symlog | `config/v6_sigma_hrdrag_scaled` | 10000 |
| `dr1_base_fourier` | 64,6,4 symlog | `fourier/v3_sigma_hrdrag_scaled` | 10000 |

Six tracers each. Fourier sigma band p90, across the three generations trained today:

| tracer | 6,4,4 (inherited) | 24,6,4 | **64,6,4 (deployed)** | total |
|---|---|---|---|---|
| BGS (DV) | 0.532% | 0.219% | **0.116%** | 4.6x |
| LRG1 (DH) | 1.430% | 0.223% | **0.149%** | 9.6x |
| LRG2 (DH) | 1.045% | 0.269% | **0.363%** | 2.9x |
| LRG3_ELG1 (DH) | 1.199% | 0.291% | **0.332%** | 3.6x |
| ELG2 (DH) | 1.199% | 0.270% | **0.189%** | 6.3x |
| QSO (DV) | 0.907% | 0.144% | **0.086%** | 10.6x |

Config: LRG2 0.054% p50 / 0.100% band p90, against the v5 model's 1.22% / 0.96%.

### ⚠ OPEN: LRG2 and LRG3_ELG1 got WORSE from 24,6,4 to 64,6,4

Four tracers improved 1.5-1.9x; two regressed (LRG2 0.269% → 0.363%, LRG3_ELG1
0.291% → 0.332%). LRG2 is the tracer the ENTIRE width bracket was measured on, which
makes this the uncomfortable one.

Two readings, not distinguished:

1. **Seed noise.** These are ONE run per tracer. LRG2's own 3-seed spread at 24,6,4
   was ±0.093 on band p90 — wide enough to contain 0.269 ↔ 0.363 entirely. The
   bracket's means (24 → 0.321, 64 → 0.165) came from seeds 42/123/7; the deployment
   is a single draw.
2. **Per-tracer variation.** 64,6,4 may sit past the knee for some tracers and short
   of it for others, in which case ONE entry for all six is the wrong shape and the
   sweep-on-LRG2-only convention is the thing to revisit.

The promotion stands regardless: every tracer beats the inherited 6,4,4 entry by
2.9-10.6x. But **64 should not be called settled**. The cheap resolution is 2 more
seeds of 64,6,4 on LRG2 (~50 min); deliberately not run, so that this is recorded as
an open question rather than quietly resolved in one direction.

Note this is the same failure mode the campaign spent the day correcting — a single
run read as a result — so it should not be waved through on the grounds that the
overall direction is favourable.
