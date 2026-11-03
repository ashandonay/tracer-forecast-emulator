# autoresearch — `dr1_base_omegak_w_wa_fourier_fidcoords`

Architecture search for the BAO σ-emulator on the **fiducial-coordinates Fourier**
labels (`--space fourier --coords fiducial`, quantity `fourier_fidcoords`, bao/§135–§138),
cosmo model `base_omegak_w_wa`, DR1. Branch cut from `fid-frame-covariance` (PR #73),
the only place `fourier_fidcoords` exists.

## The data

`bao/training_data/dr1/base_omegak_w_wa/fourier_fidcoords/v1_sigma_hrdrag_scaled`
(`scale_data.py v1 'sigma_*:hrdrag'`). 20k rows per tracer, 16k train / 4k test,
generated 2026-11-02 (`generate_covar_data.py --space fourier --coords fiducial
--cosmo-samples …/dr1_tempered/base_omegak_w_wa_T2.npz --cosmo-uniform-fraction 0.2
--cosmo-uniform-quantile 0.001 --seed 1`). Inputs N_tracers, Om, Ok, w0, wa, hrdrag;
targets σ_DH, σ_DM, ρ (σ_DV for BGS/QSO). 48–62 failed per 20k.

Search tracer LRG2, `EMULATOR_LOG_NORMALIZE=1`, selection metric `cov` throughout.

NB `scale_data.py` does not carry `from_cosmo_samples` into the scaled copy; every
stratified statistic below reads the flag from the unscaled `v1/` file and asserts
the `x` arrays are identical (they are, row for row).

### Statistics used

`validate.py --physical`'s default band (Om 0.25–0.45) contains 448/2839 test rows
from the 20% uniform part, which E0 shows is ~15× harder to interpolate. Its p90 is
therefore set mostly by those rows. Every table reports both:

- **band** — util.DEFAULT_BANDS, Om ∈ [0.25, 0.45], all rows (comparable with earlier
  campaigns).
- **bandT** — the same band restricted to `from_cosmo_samples == 1`, i.e. the tempered
  DR1 posterior that bedcosmo actually queries. This is the bulk statistic.
- **unif** — the uniform rows, all Om: the tail.

`validate.py` gained `--save-pred DIR` on this branch (best-epoch test predictions,
physical units), so all three come from one run.

## E0 — Data characterization (2026-11-02)

LRG2, scaled set (σ below is σ·hrdrag; ratios are unaffected).

| | tempered (80.3%) | uniform (19.7%) |
|---|---|---|
| Om 5–95% | 0.201–0.402 | 0.157–0.476 |
| Ok | −0.11–0.26 | −0.24–0.27 |
| w0 | −1.96–−0.16 | −2.81–−0.08 |
| wa | −2.86–1.11 | −2.78–1.47 |
| hrdrag | 90–114 | 86.5–130 |
| log10 σ_DH p1/p50/p99/max | 1.16 / 1.63 / 2.23 / **5.85** | 0.97 / 1.83 / 2.47 / 2.66 |

- **Dynamic range is small next to config/v3's.** σ_DH spans 1.26 dex p1–p99
  (config/v3 over the old box: 3.76 dex; max 7.75). The tempered prior removed the
  10-decade degenerate tail the original `dr1_base_omegak_w_wa_config` campaign was
  fighting; Om only reaches 0.53.
- **A handful of extreme rows survive, and they are in the TEMPERED part**: max
  σ_DH 10^5.85, σ_DM 10^6.37 scaled. Top 0.5% of σ_DH sits at Om ≈ 0.47,
  Ok ≈ −0.24, w0 ≈ −1.8 (closed, phantom). Only 0.02% of rows exceed the physical
  σ < 100 detect cap, so `cov` selection ignores them. In symlog space the top 0.1%
  carry 5.6% / 9.2% of σ_DH/σ_DM variance (max |z| 15/21) — not outlier-dominated.
- **ρ has the heavy tail** in z-space: top 0.1% carry 26% of its variance (min
  −0.94 vs p1 −0.48). |ρ| never exceeds 0.95.

### Local-quadratic interpolation floor

Each test row is predicted by a full quadratic (28 coefficients) fit to its K nearest
train rows in z-scored input space, in log σ / raw ρ. No net, no schedule. It is a
floor on what the DENSITY supports, not a bound on what a net can do (a net shares
information globally).

| K | σ_DH bandT p50 / p90 | σ_DH band p50 / p90 | σ_DH unif p50 / p90 | σ_DM bandT p50 / p90 | ρ bandT p90 |
|---|---|---|---|---|---|
| 40 | 0.068% / 0.345% | 0.091% / 1.04% | 1.80% / 18.7% | 0.091% / 0.464% | 2.1e-3 |
| 80 | **0.068% / 0.296%** | 0.089% / 1.01% | 1.78% / 16.5% | 0.089% / 0.427% | 1.9e-3 |
| 160 | 0.090% / 0.355% | 0.112% / 1.06% | 1.69% / 14.8% | 0.113% / 0.562% | 2.4e-3 |

- **The uniform rows are ~20× harder than the tempered ones** at the same Om
  (band&uniform p50 1.16% vs bandT 0.068%). They fill a box ~2× wider per axis in
  w0/Ok/hrdrag at a quarter of the rows — ~1% of the tempered density in 6D.
- **The default-band p90 is set by the uniform rows** (1.01% vs bandT 0.30%). It
  cannot separate architectures on the bulk; bandT can.
- For reference, the theta-coords base Fourier campaign measured a floor of 0.0145%
  σ_DH band p50 in 3D on 16k rows. This 6D set's bulk floor is ~5× higher at the
  same row count — expected from the dimension, and the first hint that capacity
  here will be bounded by data, not width.

## E1 — Capacity screen (`screen.py`, prune only; 2026-11-02)

1200-epoch single-cosine screen, seed 42, selecting on `cov` (median covariance
log-ratio on the detectable rows). Four processes concurrent on GPU 0.

| width,blocks,expand | params | best cov |
|---|---|---|
| 8,4,4 | 2291 | 3.83e-3 |
| 16,4,4 | 8675 | 1.75e-3 |
| 16,6,4 | 12931 | 1.34e-3 |
| 24,6,4 | 28611 | 6.84e-4 |
| 32,6,4 | 50435 | 8.07e-4 |
| 48,6,4 | 112515 | 3.67e-4 |
| 64,4,4 | 132995 | 4.43e-4 |
| 64,6,4 | 199171 | 3.46e-4 |
| 64,8,4 | 265347 | 2.92e-4 |
| 96,6,4 | 446211 | **2.26e-4** |
| 128,6,4 | 791555 | 2.81e-4 |

- **Prune: everything ≤16 wide is out** (2–10× the leaders). 24 and 32 are 2–3× off
  and kept only as the lower bracket for the faithful ladder.
- The screen keeps improving to 96 and turns at 128. A short schedule favours
  fast-converging (small) nets, so if anything this under-states the large ones —
  the faithful ladder brackets 32 → 128.
- Depth at width 64: 4 < 6 < 8 blocks, monotone, ~25% per step. One seed; noted for
  E3.

## E2 — Faithful ladder (`validate.py --physical`, 3 seeds; 2026-11-02)

`--nn-model dr1_base_fourier` schedule (10000 epochs, 10 restarts, γ 0.85, lr 1e-3,
batch 256), seeds 0/1/2, selecting on `cov`, eval every 100 epochs. 8 concurrent
processes over both GPUs, ~50 min each. Mean ± std over seeds; σ columns are
relative error in %, ρ absolute.

| width (6 blocks, ×4) | params | cov | σ_DH bandT p90 | σ_DM bandT p90 | σ_DH band p50 | σ_DH band p90 | σ_DH unif p90 | σ_DM unif p90 |
|---|---|---|---|---|---|---|---|---|
| 32 | 50k | 1.61e-4 ± 0.11 | 0.066 ± 0.007 | 0.065 ± 0.004 | 0.027 ± 0.002 | 0.116 ± 0.013 | **1.50 ± 0.14** | 1.29 ± 0.06 |
| 48 | 113k | 1.32e-4 ± 0.13 | 0.055 ± 0.005 | 0.054 ± 0.006 | 0.022 ± 0.002 | **0.105 ± 0.005** | 1.62 ± 0.09 | 1.24 ± 0.13 |
| 64 | 199k | 1.22e-4 ± 0.16 | 0.051 ± 0.009 | 0.048 ± 0.006 | 0.021 ± 0.002 | 0.105 ± 0.007 | 1.84 ± 0.17 | 1.24 ± 0.04 |
| **96** | 446k | **1.03e-4 ± 0.12** | **0.043 ± 0.004** | **0.043 ± 0.006** | **0.017 ± 0.002** | 0.112 ± 0.006 | 2.14 ± 0.07 | 1.56 ± 0.16 |
| 128 | 792k | 1.20e-4 ± 0.03 | 0.051 ± 0.002 | 0.052 ± 0.002 | 0.020 ± 0.001 | 0.112 ± 0.012 | 2.05 ± 0.30 | 1.48 ± 0.23 |

ρ band p90 is 1–2e-4 everywhere: not a discriminator. Best epochs: 9800–9900 at
≤64, 9000–9900 at 96/128 — the end of the last or second-last restart cycle in
every run.

### Reading

- **The bulk knee is at 96, bracketed on both sides.** cov, bandT σ_DH/σ_DM p90 and
  band p50 all fall monotonically 32 → 96 and rise at 128: four columns, same
  ordering. 64 → 96 is ~1.5–2 seed-std on cov and bandT σ_DH; 96 → 128 is cleaner on
  bandT (0.043 vs 0.051, 128's spread is tight). Same width as 3D theta-coords base
  Fourier's 64 × 1.5, for twice the inputs.
- **The tail moves the other way.** σ_DH p90 on the uniform rows RISES with width,
  1.50% (32) → 2.14% (96) — 1.4×, ~4 seed-std. The default-band p90 (which mixes the
  two) is therefore flat at 0.105–0.116% and cannot see the knee at all. Wider nets
  fit the dense tempered core harder and interpolate the sparse uniform shell worse:
  a classic variance signature, and the motivation for E3's weight-decay arm.
- **The nets beat the E0 local-quadratic floor by ~5–7× in the bulk** (bandT p90
  0.043% vs 0.30%). The floor is a density statement about a LOCAL fit; a global net
  shares structure across the space. Do not use it as a bound on this dataset —
  it was a useful discriminator on the 3D base sets only because those nets sat
  above it.
- **Nothing has converged at 10000 epochs** (best epochs at the end). E3 doubles.

## E3 — Structure, regularization, schedule (2026-11-02, running)

### E3a — Weight decay 1e-4 at 96 (vs production 1e-5)

Motivation: E2's tail regression with width looks like variance in the sparse
uniform shell, which weight decay is the cheapest thing to try against.

| 96,6,4 | cov | σ_DH bandT p90 | σ_DM bandT p90 | σ_DH unif p90 | σ_DM unif p90 |
|---|---|---|---|---|---|
| wd 1e-5 (E2, 3 seeds) | 1.03e-4 | 0.043 | 0.043 | 2.14 | 1.56 |
| wd 1e-4 (s0, s1) | 1.01e-4 | 0.043 | 0.041 | 2.09 | 1.47 |

Indistinguishable — every column inside E2's seed std. 10× AdamW decay at lr 1e-3
neither costs the bulk nor buys the tail. Not a lever; production wd stays 1e-5.
(Third seed running for the record.)

Third seed (s2): cov 9.91e-5, σ_DH bandT p90 0.044, unif 1.90 — same conclusion.

### E3b — Pre-norm LayerNorm at 96 (`norm=layer`, model.py kwarg added on this branch)

One seed: cov 9.02e-5, σ_DH bandT p90 0.039%, σ_DH unif p90 **2.33%**. The bulk sits
at the good edge of plain-96's seed range (0.90–1.13e-4 cov), the tail at its bad
edge. Not a structural win at one seed and no motivation to buy two more: dropped.

### E3c — Doubling test (`--epochs 20000`)

| config | epochs | seeds | cov | σ_DH bandT p90 | σ_DM bandT p90 | σ_DH unif p90 | best epochs |
|---|---|---|---|---|---|---|---|
| 96,6,4 | 10000 | 3 | 1.03e-4 ± 0.12 | 0.043 | 0.043 | 2.14 | 9000–9900 |
| 96,6,4 | 20000 | 3 | 1.01e-4 ± 0.12 | 0.043 | 0.043 | 1.82 | 19400–19800 |
| 48,6,4 | 10000 | 3 | 1.32e-4 ± 0.13 | 0.055 | 0.054 | 1.62 | 9900 |
| 48,6,4 | 20000 | 1 (s0) | 9.50e-5 | 0.039 | 0.040 | 1.71 | 19800 |

- **96 has plateaued at 10000 epochs**: doubling moves cov 2% and bandT not at all,
  far inside the seed std. The best epoch still lands at the end of the run — as
  program.md warns, that alone does not mean unconverged; the doubling test is what
  decides, and it says converged.
- **48 has not**: one seed improves 33% (s0 at 10k was 1.43e-4), landing on top of
  96. So at 20000 epochs the ladder's knee may move DOWN to 48 — the capacity/rate
  confound program.md describes. Seeds 1/2 at 20000 are running for the record; they
  are not on the promotion's critical path (see E4).

## E4 — Production confirmation (`train.py`, LRG2, 10000 epochs)

Search-branch YAML entries `ar_owa_fid_w{64,96}` (same schedule as dr1_base_fourier),
every-epoch selection on `cov`, MLflow exp `ar_owa_fidcoords_confirm`. Scored on the
test split from the saved `model_best.pt` with the same stratified statistics.

| arch | cov | σ_DH bandT p90 | σ_DM bandT p90 | σ_DH band p50 | σ_DH band p90 | σ_DH unif p90 | σ_DM unif p90 | best epoch |
|---|---|---|---|---|---|---|---|---|
| 64,6,4 | 1.12e-4 | 0.048 | 0.046 | 0.018 | 0.105 | **1.74** | **1.35** | 9999 |
| **96,6,4** | **8.52e-5** | **0.037** | **0.036** | **0.014** | **0.098** | 1.98 | 1.47 | 9988 |

Production preserves the sandbox ordering on every column, tail included: 96 wins
the bulk by ~25%, 64 wins the uniform shell by ~12%. Production numbers run ~15–20%
below validate.py's at the same architecture (every-epoch vs every-100 selection),
as on earlier campaigns.

## Decision

**Promote 96/6/4, symlog, at 10000 epochs** as `dr1_base_omegak_w_wa_fourier_fidcoords`
(commit f9c3db4 on branch `bao-owa-fidcoords-arch`, cut from `fid-frame-covariance`).

- Bracketed 64 < 96 > 128 in the bulk on 3 seeds, confirmed against 64 in production.
- 10000 is a plateau for 96 (E3c), so the schedule is not leaving error on the table.
- Accepted trade-off: worse on the uniform shell than narrower nets. bedcosmo queries
  the tempered posterior; the shell exists to keep the emulator sane at the tails,
  and 2% p90 there is sane.
- Not chosen: 48 at 20000 epochs. One seed matches 96, but it is a single seed, has
  no production confirmation, and would double every training run. Recorded as the
  open alternative.

Six tracers launched 22:20 on GPU 1: `submit_train.sh --local --parallel 6 --gpu 1`,
MLflow exp `bao_base_omegak_w_wa_fourier_fidcoords_v1_hrdrag_scaled`.

## E5 — Production, all six tracers (96/6/4, 10000 epochs; 2026-11-02 22:20 → 23:50)

MLflow exp `bao_base_omegak_w_wa_fourier_fidcoords_v1_hrdrag_scaled`, GPU 1, six in
parallel, ~85 min. train.py's own post-training eval: 0 non-PD test rows on every
tracer, generator drift ≤0.001% on 40 re-labelled rows (labels are current). Test
split, physical units (σ relative %, ρ absolute); bulk = Om 0.25–0.45 ∩ tempered rows.

| tracer | target | cov | band p50 | band p90 | **bulk p90** | full p90 | uniform-rows p90 | ρ band p90 | best ep |
|---|---|---|---|---|---|---|---|---|---|
| BGS | σ_DV | 9.53e-5 | 0.016 | 0.098 | **0.041** | 0.234 | 1.02 | — | 9987 |
| LRG1 | σ_DH | 1.07e-4 | 0.020 | 0.133 | **0.052** | 0.293 | 1.79 | 3e-4 | 9931 |
| | σ_DM | | 0.015 | 0.118 | **0.037** | 0.213 | 1.19 | | |
| LRG2 | σ_DH | 8.52e-5 | 0.014 | 0.098 | **0.037** | 0.207 | 1.98 | 2e-4 | 9988 |
| | σ_DM | | 0.013 | 0.094 | **0.036** | 0.187 | 1.47 | | |
| LRG3_ELG1 | σ_DH | 9.03e-5 | 0.015 | 0.093 | **0.041** | 0.168 | 1.35 | 2e-4 | 9983 |
| | σ_DM | | 0.016 | 0.099 | **0.038** | 0.169 | 1.21 | | |
| ELG2 | σ_DH | 8.70e-5 | 0.014 | 0.072 | **0.037** | 0.136 | 1.12 | 1e-4 | 9983 |
| | σ_DM | | 0.016 | 0.076 | **0.042** | 0.152 | 1.03 | | |
| QSO | σ_DV | 1.29e-4 | 0.026 | 0.098 | **0.067** | 0.144 | 0.68 | — | 9976 |

Bulk p90 0.04–0.07% on every tracer; LRG2 (the search tracer) is not an outlier,
so the LRG2-only search transferred.

## E3c (cont.) — 48 at 20000 epochs, all three seeds: it beats the promoted entry

| validate.py, LRG2, 3 seeds | cov | σ_DH bulk p90 | σ_DM bulk p90 | σ_DH band p90 | σ_DH unif p90 | σ_DM unif p90 |
|---|---|---|---|---|---|---|
| 96,6,4 @ 10000 (promoted) | 1.03e-4 ± 0.12 | 0.043 | 0.043 | 0.112 | 2.14 | 1.56 |
| 96,6,4 @ 20000 | 1.01e-4 ± 0.12 | 0.043 | 0.043 | — | 1.82 | — |
| **48,6,4 @ 20000** | **9.47e-5 ± 0.04** | **0.039** | **0.039** | **0.080** | **1.57** | **1.14** |

48 at 2× epochs is better than 96 on EVERY column, bulk and tail, with a third of
the seed spread, at ¼ the parameters. The cov gap (8%) is under one std of 96's
spread, but the tail gap (1.57 vs 2.14, 27%) is ~6 std, and every column agrees.
This is program.md's capacity/rate confound in the flesh: at 10000 epochs the ladder
measured convergence speed, and the large net won by converging faster.

Not promoted tonight: program.md rule 3 needs production confirmation, and swapping
the entry means retraining all six tracers at 2× the cost while base trains on the
other GPU. Production confirmation of 48 @ 20000 on LRG2 launched 00:05 on GPU 1
(`ar_owa_fid_w48`, exp `ar_owa_fidcoords_confirm`, run `w48_e20k`).

### Final decision (2026-11-03)

96/6/4 @ 10000 stays primary; the 48 @ 20000 alternative is on hold (recorded in the
YAML comment, commit 10b6307 on `bao-owa-fidcoords-arch`). Its LRG2 production
confirmation was stopped at epoch 6200/20000 by request, so **48 @ 20000 has NO
production result** — only the validate.py seed sweep above. Re-opening it means
re-running that confirmation from scratch, then retraining all six tracers.

