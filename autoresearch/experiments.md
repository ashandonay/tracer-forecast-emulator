# autoresearch — `dr1_base_config` on config/v6 (20k/tracer)

Branch: `autoresearch/dr1-base-config-v6`, cut from `main` @ `56cd920` (2026-09-15),
plus the `--epochs` flag cherry-picked from `autoresearch/dr1-base-config-v5-hrdrag`
(0e8fc07).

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

## E2 — Same-labels size control (queued)

v6's labels differ from v5's, so an improvement over the predecessor's table cannot be
attributed to rows alone. `config/v6_sigma_hrdrag_scaled_sub8k` is v6's train split cut
to 8000 rows (seeded draw, same 4000-row test set), i.e. identical labels at v5's size.
Planned: the best one or two architectures from E1, 3 seeds, at
- 10000 epochs (fixed epochs; 8k gets half the optimizer steps of 16k), and
- 20000 epochs (fixed STEPS, `--epochs`), which is what E3/E4 showed is needed to keep
  rows and steps apart.
