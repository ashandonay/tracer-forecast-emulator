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

Logs: `dev/v6/ladder_{raw,log}_gpu{0,1}.{tsv,log}` (gitignored).

## E2 — Same-labels size control (queued)

v6's labels differ from v5's, so an improvement over the predecessor's table cannot be
attributed to rows alone. `config/v6_sigma_hrdrag_scaled_sub8k` is v6's train split cut
to 8000 rows (seeded draw, same 4000-row test set), i.e. identical labels at v5's size.
Planned: the best one or two architectures from E1, 3 seeds, at
- 10000 epochs (fixed epochs; 8k gets half the optimizer steps of 16k), and
- 20000 epochs (fixed STEPS, `--epochs`), which is what E3/E4 showed is needed to keep
  rows and steps apart.
