# autoresearch — `dr1_base_config` on hrdrag-scaled config/v5

Branch: `autoresearch/dr1-base-config-v5-hrdrag`, cut from `main` @ `17e1b0e`
(includes the `prepare.py` rho fix, PR #23, so `validate.py` is authoritative
again, unlike during the v5 campaign).

Predecessor: `autoresearch/dr1-base-config-v5` (E0–E5 there). It promoted
**6/4/4 + `log_normalize`** on unscaled config/v5 and deployed models whose
median error is ~10× worse than the June config/v4 models (24/6/4, raw).

**The question.** Is σ's `1/hrdrag` dependence what took us from 24/6/4-raw
to 6/4/4-symlog and made the errors larger? If so, training on
`sigma_*:hrdrag`-scaled targets should (a) make the raw arm competitive
again, (b) move the capacity knee back up, and (c) lower physical-unit error.

---

## E0 — Why hrdrag is the suspect (2026-09-14)

### E0.1 v1–v4 never carried hrdrag

Fitting `log σ = a + b·log N + poly(Om) + c·log hrdrag` on the stored labels:

| dataset | d log σ / d log hrdrag |
|---|---:|
| config/v1–v4 | **0.000** (bao/§103 bug: hrdrag inert) |
| config/v5 | **−1.000** (fixed; σ ∝ 1/hrdrag exactly, bao/§120) |

So every June-era model learned a function of (Om, N) only; hrdrag was a
dead input. v5 is the first config set in which σ spans the extra factor 100
of `hrdrag ~ U(10, 1000)`.

### E0.2 Multiplying hrdrag back out recovers v4's distribution

LRG2 `sigma_DH_over_rd`, train split, percentiles:

| | 1% | 50% | 99% | max |
|---|---:|---:|---:|---:|
| config/v4 | 0.0111 | 1.87 | 21.4 | 25.4 |
| config/v5 | 0.00179 | 0.448 | 29.4 | 187 |
| v5 × hrdrag / 99.08 | 0.00924 | 1.76 | 20.9 | 25.8 |

The v5 "no-detection tail" to σ ≈ 187 is the 9% of draws with hrdrag < 99.08
(the fiducial), stretched by up to 10×. Residual v4→v5 differences are the
real relabelling (n(z) rework etc.): ELG2 σ ~10–25% lower, LRG2 ρ bending to
−0.60 at high σ where v4 flattens near −0.50.

### E0.3 The tail share collapses back to v4's level

Share of standardized variance in the top 0.1% of rows (predecessor E0.2's
metric, recomputed here through `prepare.py`; reproduces its numbers exactly):

| LRG2, train | raw arm | symlog arm |
|---|---:|---:|
| config/v4 | 0.8% | — |
| config/v5 | 22.5% | (0.7%) |
| **config/v5_sigma_hrdrag_scaled** | **0.99%** | 0.67% |

On this metric the scaled set is a v4-like problem again. That is what
made raw z-scoring viable in June and unviable on v5 (predecessor E4:
symlog beat raw 32× at p90), so the arm decision has to be re-run.

### E0.4 Harness notes

- Data: `config/v5_sigma_hrdrag_scaled`, made by
  `scale_data.py .../config/v5 'sigma_*:hrdrag'` (ρ unscoped, untouched;
  σ columns exactly v5 × hrdrag, verified to machine precision).
- `validate.py --physical` needs no change for scaled data: σ is scored by
  per-row relative error, and a per-row multiplicative scale cancels exactly;
  ρ is unscaled. The symlog `linthresh` is derived from the scaled train split,
  which is what `train.py` does on the same directory.
- Remaining confound, NOT addressed by E1: v5 has 8000 train rows vs v4's
  40000 (5× fewer gradient steps per epoch at batch 256).

---

## E1 — Faithful ladders on the scaled set, both arms (DONE 2026-09-14)

### Results (LRG2 σ_DH, mean of 3 seeds; relative error in physical units)

| arch | params | raw mse | raw p50 | raw p90 | raw band p90 | log mse | log p50 | log p90 | log band p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,4,4 | 623 | 3.973e-04 | 0.202% | 2.50% | 1.20% | 5.669e-04 | 0.221% | **0.70%** | **0.51%** |
| 6,4,4 | 1317 | 3.910e-04 | **0.161%** | **1.35%** | **0.69%** | 4.886e-04 | 0.469% | 1.00% | 0.80% |
| 8,4,4 | 2267 | 3.703e-04 | 0.233% | 3.04% | 1.29% | 4.298e-04 | 0.438% | 1.12% | 0.96% |
| 12,4,4 | 4935 | 3.762e-04 | 0.236% | 4.57% | 1.64% | 4.712e-04 | 0.494% | 1.11% | 0.96% |
| 16,4,4 | 8627 | 3.455e-04 | 0.208% | 4.03% | 1.49% | 4.937e-04 | 0.606% | 1.41% | 1.08% |
| 24,6,4 | 28539 | 3.616e-04 | 0.254% | 3.64% | 1.18% | 4.777e-04 | 0.575% | 1.50% | 1.35% |
| 48,6,4 | 112371 | 3.828e-04 | 0.371% | 9.14% | 2.31% | — | — | — | — |

Band = Om ∈ [0.25, 0.45). Raw maxima stay 200–2200% on every raw row; symlog
maxima 55–74%.

**Harness cross-check PASSED, exactly.** On unscaled v5, `validate.py`
post-PR #23 reproduces the predecessor's `dev/physical_v5.py` to every digit:
symlog 6,4,4 mse 4.741e-04 / p50 0.474% / p90 1.22% / band p90 0.96%; raw
24,6,4 mse 8.403e-04 / p50 1.136% / p90 38.59% / band p90 16.76%. Scaled and
unscaled numbers in this file are therefore directly comparable.

### Reading

- **hrdrag scaling rescues the raw arm**: 24,6,4 raw p90 38.59% → 3.64%, band
  16.76% → 1.18%. Raw 6,4,4 has the best median anywhere (0.161%, 3× the
  deployed 0.474%) and the best band p90 (0.69%), but raw still leaves
  100s-of-% misses on a handful of rows, so it loses on full-box p90.
- **Symlog also improves**: best symlog p90 0.70% (4,4,4) vs deployed 1.22%.
- **24/6/4 does NOT come back.** Not the winner in either arm. Big nets'
  best epochs sit at 1000–2000 (overfitting) while 4–6-dim nets peak at 9000.
- **The knee is not bracketed below in the symlog arm**: 4,4,4 is its smallest
  AND best. Seed spread is wide (4,4,4 p90 0.47–0.83%), so 4/6/8 are near-tied.
- Interim hypothesis: the capacity ceiling is set by 8k rows, not by hrdrag →
  tested in E2.

LRG2, 3 seeds (42/123/7), full production schedule, `validate.py --physical`.
Scripts/logs in gitignored `dev/hrdrag/`.

- raw: 4,4,4 · 6,4,4 · 8,4,4 · 12,4,4 · 16,4,4 · 24,6,4 · 48,6,4
- symlog: 4,4,4 · 6,4,4 · 8,4,4 · 12,4,4 · 16,4,4 · 24,6,4
- harness cross-check on UNSCALED v5: symlog 6,4,4 and raw 24,6,4, to confirm
  `validate.py` (post-PR #23) reproduces the predecessor's E4 numbers
  (1.219% / 38.59% σ_DH p90) before any comparison is drawn against them.

## E2 — Data-size control: config/v4 cut to 8k (queued after E1)

Interim E1 (9/15 jobs) said scaling rescues the raw arm and lowers error, but
does NOT bring back 24/6/4: large nets peak at epoch 1000–1500 and overfit, and
the best median (~0.15%) is still ~8× the deployed v4 model (0.020%). That
points at the 8k-row training set rather than at hrdrag.

Control: `config/v4_sub8k` (new dir in scratch) — a random subsample of v4 LRG2,
`np.random.default_rng(0)`, no replacement, 8000 train / 2000 test, i.e.
exactly v5's split sizes. v4 has no hrdrag dependence, so it is the closest
existing stand-in for "scaled v5 at v4's label set".

- raw and symlog ladders: 4,4,4 · 6,4,4 · 8(raw/log),4,4 · 12,4,4 · 24,6,4 · 48,6,4 (raw)
- anchor: raw 24,6,4 on FULL v4 (40k), to confirm this harness reproduces
  v4-level accuracy at the size it was selected on.

Reading: if v4_sub8k also loses 24/6/4 and lands near scaled-v5's errors, data
size is the cause; if v4_sub8k still reaches ~0.02% with 24/6/4, the v5 labels
themselves (post-regeneration) are harder.

### Results (2026-09-14; all 3 seeds)

LRG2 σ_DH, mean over seeds:

| arch | v4_sub8k raw p50 / p90 / band p90 | v4_sub8k log p50 / p90 / band p90 | best epochs (raw; log) |
|---|---|---|---|
| 4,4,4 | 0.137% / 3.46% / 0.99% | 0.198% / 0.57% / 0.34% | 9000; 9000 |
| 6,4,4 | 0.101% / 2.19% / 0.61% | 0.105% / 0.32% / 0.19% | 9000; 9000 |
| 8,4,4 | **0.099% / 1.57% / 0.60%** | 0.095% / 0.31% / 0.25% | 9000; 9000 |
| 12,4,4 | 0.105% / 1.96% / 0.71% | **0.066% / 0.22% / 0.14%** | 9000; 9000 |
| 24,6,4 | 0.114% / 2.33% / 0.86% | 0.118% / 0.29% / 0.22% | 4000–8000; 4000–6000 |
| 48,6,4 | 0.159% / 5.08% / 0.85% | — | 3000–6500 |
| **24,6,4 on FULL v4 (40k)** | **0.024% / 0.36% / 0.14%** | — | 9000 |

The anchor reproduces the deployed v4 model's regime (deployed 0.020% / 0.228%),
so the harness can reach v4 accuracy when given v4's data.

### Decomposition of the deployed gap (σ_DH median / p90)

| step | median | p90 |
|---|---:|---:|
| deployed v5 (unscaled, log 6,4,4) | 0.474% | 1.22% |
| + hrdrag scaling (best: log 4,4,4) | 0.221% | 0.70% |
| swap v5 labels → v4 labels, still 8k (best: log 12,4,4) | 0.066% | 0.22% |
| 8k → 40k rows (raw 24,6,4, same arch 0.114% / 2.33% at 8k) | 0.024% | 0.36% |

- **hrdrag scaling: ~2× median.** Real, but the smallest of the three factors.
- **v5's labels are ~3× harder than v4's at equal size** (both p50 and p90, best
  of each). Consistent with the plots: steeper ρ bend at high σ, messier low-Om
  corner.
- **Data size: ~5× median, ~6× p90** for the same 24,6,4 raw net.
- **24/6/4 is a 40k-row architecture.** At 8k even v4's own labels do not select
  it: raw knee at 8,4,4, symlog at 12,4,4 (both bracketed: 24,6,4 worse, and its
  best epochs drop to 4000–6000 = overfitting). The June choice was a property
  of the data VOLUME, not of the hrdrag bug.
- **At 8k, symlog beats raw on p90 even on v4** (0.22% vs 1.57%). The June
  raw-over-symlog decision was made at 40k and does not transfer down.
- Not tested: symlog at 40k (the anchor is raw only).

## E3 — Learning curve: is more Fourier data worth ~3 days of generation? (running)

Question: fourier/v2 has the same 8k rows, the same 1/hrdrag law, and the same
promoted 6/4/4-symlog as config/v5. Before generating a 50k fourier/v3 (~66–70 h
locally at 32 workers, measured from gen_2026-09-07), measure how error falls
with N on the data that exists.

- **Fourier**: `fourier/v2_sigma_hrdrag_scaled` LRG2, train cut to 2k / 4k
  (nested: first n of `default_rng(1).permutation`), 8k = full; all sizes share
  the full 2000-row test split. Symlog, 6,4,4 (deployed) and 12,4,4 (so a
  small net saturating does not flatten the curve), 3 seeds.
- **Calibration on config/v4**: `v4_sub2k` / `v4_sub4k` (nested inside
  `v4_sub8k`, same 2000-row test), raw 24,6,4. With E2's 8k and 40k points this
  gives a 2k→40k curve where the 40k answer is MEASURED — does extrapolating the
  2k→8k slope predict it? That calibrates how far to trust the Fourier
  extrapolation.
- Protocol caveat: fixed 10000 epochs, so steps ∝ N (production's protocol).
  Small-N points are also less trained; the v4 calibration carries the same
  bias, which is the point of running it under the same protocol.

### Results (2026-09-14, 3 seeds each; LRG2 σ_DH p50 / p90 / band p90)

| N train | fourier log 6,4,4 | fourier log 12,4,4 | config/v4 raw 24,6,4 |
|---:|---|---|---|
| 2k | 1.83% / 5.27% / 4.40% | 1.59% / 4.56% / 3.65% | 0.107% / 1.68% / 0.58% |
| 4k | 0.93% / 2.98% / 2.55% | 1.95% / 4.76% / 4.46% | 0.100% / 2.07% / 0.80% |
| 8k | 0.91% / 2.70% / 2.00% | 1.55% / 4.22% / 2.97% | 0.114% / 2.33% / 0.86% |
| 40k | — | — | **0.024% / 0.36% / 0.14%** |

- **The calibration FAILS, and that is the result.** On v4 the fixed-epoch curve is
  FLAT from 2k to 8k (0.107 → 0.100 → 0.114%), then drops 5× at 40k. Extrapolating
  2k→8k would have predicted no gain at all. So under this protocol a small-N
  learning curve does NOT predict the value of more rows, and the flat Fourier
  4k→8k segment (0.93 → 0.91%) cannot be read as "more data won't help".
- **Which suggests the 40k gain is not (only) data.** At fixed 10000 epochs and
  batch 256, 40k rows get 5× the optimizer steps of 8k (1.56M vs 0.31M). A curve
  that is flat over 2k–8k and then jumps is what a STEP-count effect looks like,
  not a sample-count one. Untested — needs 8k trained for 5× the steps (E4).
- Fourier 12,4,4 is worse than 6,4,4 at every N, best epochs 1000–1500 at 8k
  (overfitting); the 6,4,4 capacity call holds on scaled data.
- **Not a label-noise floor.** Local-quadratic LOO scatter of log(σ_DH·hrdrag):
  fourier/v2 0.012% median (0.001% in the Om band) vs config/v5 0.009% (0.001%).
  Fourier labels are as smooth as config's; its ~0.9% error is ~75× above the
  floor, so the limit is learning, not the data's own noise.

## E4 — Steps, not rows? 8k trained for 5× the epochs (DONE 2026-09-14)

E3's calibration showed v4 error flat over 2k–8k rows then 5× better at 40k,
under a protocol where 40k rows also get 5× the optimizer steps. E4 separates
the two: 8k rows × 50000 epochs = 40k rows × 10000 epochs at batch 256
(~1.56M steps). The schedule stretches with it (same 10 restarts, same γ), and
eval every 2500 epochs = the anchor's eval-every-500 in steps.

`validate.py` gained `--epochs` (sandbox edit; default = prepare.TOTAL_EPOCHS,
so every earlier number is unaffected).

Runs, 3 seeds each, all LRG2:
- `config/v4_sub8k` raw 24,6,4 — direct comparison with E2's 40k anchor
  (0.024% / 0.36%) and 8k-at-1× (0.114% / 2.33%).
- `fourier/v2_sigma_hrdrag_scaled` symlog 6,4,4 — 1×: 0.91% / 2.70%.
- `config/v5_sigma_hrdrag_scaled` symlog 4,4,4 — 1×: 0.221% / 0.70%.

Reading: v4_sub8k at 5× near 0.024% ⇒ the 40k gain is steps, and longer
training on existing data is the fix (no fourier/v3 generation). Near 0.11% ⇒
rows matter, generate.

Note: from E4 on, this campaign runs from the worktree
`~/desilike-emulator-hrdrag` (the main checkout was switched to
`zeff-fiducial-frame` with unrelated uncommitted work at 16:26, after E1–E3
finished). E1–E3 logs remain in the main checkout's gitignored
`autoresearch/dev/hrdrag/`; E4 logs are in the worktree's `autoresearch/dev/steps/`.

### Results (LRG2 σ_DH, 3 seeds; p50 / p90 / band p90, per-seed p50 in brackets)

| run | 1× epochs (10000) | **5× epochs (50000)** | 40k rows, 1× |
|---|---|---|---|
| v4_sub8k raw 24,6,4 | 0.114% / 2.33% / 0.86% | **0.052% / 0.99% / 0.31%** [0.023, 0.042, 0.090] | 0.024% / 0.36% / 0.14% |
| fourier scaled log 6,4,4 | 0.91% / 2.70% / 2.00% | **2.12% / 5.59% / 4.93%** [3.64, 1.54, 1.17] — worse | — |
| v5 scaled log 4,4,4 | 0.221% / 0.70% / 0.51% | **0.256% / 0.86% / 0.55%** [0.29, 0.25, 0.22] — no gain | — |

Best epochs at 5×: v4 24,6,4 10000/25000/45000; fourier 6,4,4 2500/2500/5000;
v5 4,4,4 17500–47500.

- **On v4 labels, steps are about half the 40k gain.** Median 0.114 → 0.052%
  (2.2×) and p90 2.33 → 0.99% (2.4×) from steps alone, vs 4.8× / 6.5× total
  to 40k. In log terms roughly half steps, half rows. One seed (s123) reaches
  the 40k anchor's median (0.023%); seed spread is large, p90 still ~3× the anchor.
- **Fourier gets WORSE with more steps.** Best test loss at epoch 2500–5000
  (the first restart cycle), then test error climbs — overfitting 8k rows.
  So for fourier the limit is generalisation, which more ROWS address and more
  steps do not.
- **v5 4,4,4 is saturated.** More steps change nothing (within seed spread);
  623 params is capacity-limited, which is why larger nets were tried in E1 —
  and those overfit at 8k. Same conclusion: rows, then re-search capacity.
- **Decision input for fourier/v3:** generation is justified. Longer training
  alone is not a fix for either production emulator.

Caveat: eval every 2500 epochs is coarse for the fourier runs' early optimum.

⚠ main moved after E1–E4 (b1e53d8, 2026-09-14): BAO generators now derive
z_eff per sample from N_tracers in both spaces. config/v5 and fourier/v2 labels
predate it (sub-percent shift per shapefit CHANGELOG §159). Conclusions about
learnability stand; any NEW dataset must be generated from main ≥ b1e53d8.
