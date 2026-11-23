# ShapeFit forecast pipeline — Changelog

Running log for the full-shape (ShapeFit) forecast pipeline. Conventions and
policies are inherited from `bao/CHANGELOG.md` (no fudge factors; physics
correctness beats reference-matching; every number that becomes a training
label gets a regression harness).

> **Frozen at §172.** No new entries are added to this file. Changes from
> here on are recorded by version in the root `CHANGELOG.md`.

## READ THIS FIRST — conventions, and how to not be misled

This is a dated lab notebook, ~15k lines. Entries are NOT revised when a later
one overturns them, so **an entry read in isolation may state a conclusion that
was subsequently refuted.** Before acting on any section, grep forward for its
number.

**Numbering.** Early entries are `## N.`; from §19 on they are `## §N —`, with
letter suffixes for follow-ups written later (`§126`/`§126d`, `§127`/`§127g`,
`§145`/`§145a`/`§145b`/`§145c` are separate entries, not duplicates). Missing
numbers — 89-92, 120, 121, 136, 137, 141, 143, 148, 153 — were skipped, not
deleted.

**`S<N>` means `§<N>` IN THIS SAME FILE**, the same convention bao uses for its
own sections. The prefixes are interchangeable and file-local. Since
bao/CHANGELOG.md also numbers §N and the ranges overlap — bao §104 and shapefit
§104 are entirely different entries — **always qualify cross-file citations as
`bao/§104` / `shapefit/§104`.**

**Package name.** Entries before 2026-10-21 call the package `desilike_emulator`
and the checkout `~/desilike-emulator`; both are now `tracer_forecast_emulator`
and `~/tracer-forecast-emulator`. Read the old names as the new ones.

**Supersession is marked in-place** as `**SUPERSEDED by §N (date):**` at the top
of the affected entry, where anyone has remembered to. Absence of a marker is
not evidence an entry still stands. This file carries 11 `CORRECTION`s, 8
`WRONG`s and a `RETRACTION` in its body — that density is normal for the
notebook and is the point of it, but it means later entries beat earlier ones.

### Index of entries a later one corrects  (44 of them)

Machine-derived: `A -> B` means entry B's body announces a CORRECTION,
RETRACTION, REVERSAL or SUPERSEDES naming A. **Read B before acting on A.**

```
§1 -> §5   §7 -> §8   §8 -> §10   §14 -> §21   §17 -> §60   §19 -> §44
§21 -> §22   §26a -> §29   §26c -> §29   §27 -> §28, §29   §27a -> §43
§31 -> §32   §42 -> §54, §159   §43 -> §46   §44 -> §45   §48 -> §49, §50, §79
§49 -> §50   §53 -> §58   §54 -> §58   §55 -> §58   §57 -> §58, §63
§61c -> §62   §64 -> §126   §68 -> §70   §73 -> §75, §126   §74 -> §75
§83 -> §84   §85 -> §86, §87   §105 -> §106   §106 -> §108   §107 -> §152
§109 -> §111   §118 -> §140   §131 -> §132   §132 -> §145a   §133 -> §145a
§134c -> §147   §145a -> §151   §145c -> §151   §150 -> §151, §152
§155 -> §156   §167 -> §171   §168 -> §171
```

This is a keyword scan, so treat it as a prompt to check rather than a verdict:
a few pairs are passing mentions rather than real corrections, and an entry
absent from this list is NOT thereby confirmed — a later section can refute an
earlier one without using any of those words. Only two targets (§116, §118 in
bao) carry an in-place marker at their top; the rest are listed only here.


**Policy inherited from bao/CHANGELOG.md**: no fudge factors; physics
correctness beats reference-matching; every number that becomes a training label
gets a regression harness. Randoms-derived survey geometry IS permitted (it is
instrument design, not DESI results); anything tuned to reproduce DESI\'s answer
is not.


## 1. 2026-07-27 — Ground-up rebuild on the production BAO machinery

The pre-existing `shapefit/` content (`prep_covar.py`, `prep_mean.py`,
`run_single_fisher.py`, `run_prep_covar.sh`) predated all production BAO work
and was deleted: single z-bin toy with a flat `area=14000` footprint, a
hardcoded `b0=0.84` amplitude-scaled bias, no n(z)/HOD/V_eff, the
`peakaverage` de-wiggling default (mislabels σ ~2× across wide priors, bao
§"de-wiggling"), `cov_*` targets that bypass every name-prefix inference
guard, and a `w0_fde`/`wa_fde` typo that meant the w0/wa cosmology never
reached cosmoprimo.

New pipeline (see README.md for the full decision table):

- `core.py::build_shapefit_likelihood` — the bao 21-step spine minus every
  reconstruction step. Shared survey physics imported from `bao/core.py`
  unchanged (HOD b1 + assembly bias + interlopers, n(z) slices, FKP V_eff →
  n_eff Brent mapping, 1-loop pre-recon Σ, SSC, `_cov_to_array`, sampling
  engine). Full-shape specifics: `ShapeFitPowerSpectrumTemplate(
  apmode="qisoqap", with_now="wallish2018")` with `dn` fixed; Kaiser theory
  (pluggable `theory_cls`); FS band kernel `dF/dk ∝ k²` over the fit band
  replacing the BAO Silk kernel in the V_eff mapping and the z_eff weight;
  ells (0,2), klim [0.02, 0.2, 0.005]; FoG in quadrature with Σ∥ (Kaiser has
  a single Gaussian damping, no Lorentzian); no broadband (sn0 only), no
  recon-shot cov term.
- `fourier_space.py` — Fisher → Schur-marginalize all nuisances → 4×4
  (qiso, qap, df, dm) → physical basis via `J = diag(1, 1, f_sigmar_fid, 1)`,
  `m = m_fid + dm` → targets `[sigma_qiso, sigma_qap, sigma_f_sigmar,
  sigma_m] + 6 rho_*` (prefix-compatible with the util/bedcosmo guards).
  Mean worker: `ShapeFitPowerSpectrumExtractor(z=z_eff_tracer,
  with_now="wallish2018")`, runtime params via `_to_mean_extractor_params`
  (Omega_m includes the neutrino density the legacy mapping dropped —
  verified: at the DESI fiducial the extractor returns qiso=qap=1 exactly and
  f_sigmar/m bit-match the covar template's fids).
- Generators + `generate_training_data.sh` (`--quantity covar|mean`, version
  resolved once for all tracers), `regress_sigmas.py` (6 tracers × 8
  cosmologies, exact-equality compare; baseline `golden_4cfd6bec.npz`, 1158
  arrays, all finite), `validate_forecast.py`.
- `util.py`: `get_pipeline` shapefit branches rewired to the new modules
  (explicit-path module loading to avoid the bao/shapefit `core` name
  collision); `to_extractor_params` `w0_fde→w0_fld` fixed in place.
  `model_config.yaml` key `base` → `default` so every `--cosmo-model` finds
  hyperparameters.

Fiducial validation (Kaiser, DR1 passed counts, DESI fiducial cosmology):

| tracer | z_eff | σ(qiso) | σ(qap) | σ(f_sigmar) | σ(m) | σ(fsr)/fsr |
|---|---|---|---|---|---|---|
| BGS       | 0.292 | 0.0149 | 0.0462 | 0.0453 | 0.0500 | 9.6% |
| LRG1      | 0.508 | 0.0096 | 0.0302 | 0.0352 | 0.0345 | 7.4% |
| LRG2      | 0.704 | 0.0077 | 0.0241 | 0.0279 | 0.0276 | 6.0% |
| LRG3_ELG1 | 0.945 | 0.0069 | 0.0208 | 0.0163 | 0.0218 | 3.7% |
| ELG2      | 1.303 | 0.0111 | 0.0312 | 0.0185 | 0.0239 | 4.6% |
| QSO       | 1.343 | 0.0172 | 0.0504 | 0.0303 | 0.0315 | 7.7% |

σ ordering tracks V_eff·nP; fractional f_sigmar errors sit in the DESI DR1
full-shape 4–10% band (qualitative anchor; expected on the tight side —
Kaiser, Gaussian cov, no window/systematics). ρ(qap, f_sigmar) ≈ −0.66…−0.72
across all tracers (AP–RSD degeneracy); ρ(f_sigmar, m) mildly negative.
The 8-point cosmology grid (ω_cdm ∈ [0.05, 0.30], h ∈ [0.45, 0.90],
ln10A_s ∈ [2.3, 3.7], w0wa) produced finite, smoothly-varying σ everywhere —
no wallish2018 instabilities.

## 2. 2026-07-27 — Ω_m domain guard (wallish2018 fails at Ω_m ≳ 3)

The first 256-sample LRG2 generation run showed a 41% failure rate (37% for
the mean pipeline). Root cause: the omega-basis LHS box (`omega_cdm` ∈
[0.01, 0.99] × `h` ∈ [0.2, 1.0], inherited from the legacy shapefit priors
and bedcosmo's `prior_args_fs.yaml`) reaches derived Ω_m =
(ω_cdm+ω_b+ω_ν)/h² ≈ 17 in the high-ω_cdm/low-h corner. There cosmoprimo's
**wallish2018** de-wiggling filter itself produces non-finite `pknow`
(`CubicSpline: y must contain only finite values`, `bao_filter.py:420`) —
every observed failure had Ω_m ≳ 2.9. This is a *different* corner from the
BAO de-wiggling saga (whose (Om, hrdrag) box capped Om ≤ 0.99 by
construction): wallish2018 is the right engine, but no engine is expected to
be meaningful at Ω_m ~ 10.

Fix: `core._check_omega_m` — a fail-fast domain constraint Ω_m ∈
[0.01, 0.99] raised inside both cosmology mappings (covar + mean workers),
mirroring the BAO Om box. Rejected draws cost microseconds (no CLASS init);
the sampling rejection loop refills. Measured after the guard: ~65% of the
raw LHS box is out-of-domain (fast-rejected); **in-domain failure rate
0/21**; the 6×8 regress grid is entirely in-domain and bit-identical to
`golden_4cfd6bec.npz` (193/193 arrays checked on LRG2).

Consequences to carry forward:
- The emulator's valid domain is Ω_m ∈ [0.01, 0.99]; **bedcosmo's fullshape
  prior must enforce the same constraint** (its `constraints:` machinery in
  models.yaml is the natural place) or it will query outside the training
  domain.
- The LHS acceptance rate against the raw box is ~35% by construction —
  generation-time "failed" counts are dominated by the fast domain
  rejection, not compute.

## 3. 2026-07-27 — End-to-end round trip verified

Smoke datasets (LRG2, v99: covar n=256, mean n=512, both regenerated
in-domain after §2) through `train.py --analysis shapefit --quantity
{covar|mean} --cosmo-model base --dataset dr1 --tracer-bin LRG2` →
`eval.py --model-path <deploy .pt>`:

- `model_config.yaml` `default` key resolves for the cosmo model; checkpoint
  records analysis/quantity/param_names/target_names; deploy checkpoint
  lands at `models/dr1/base/{covar|mean}/v99/LRG2.pt`.
- eval auto-selects the ground-truth quantity from the checkpoint, draws
  from the checkpoint's param_names, skips domain-rejected draws (the
  rejection counts in eval logs are the Ω_m guard), and the
  `sigma_`/`rho_` name-prefix transforms apply end to end.
- v99 is smoke-scale only (accuracy numbers are meaningless); production
  training needs the full `generate_training_data.sh` runs.

## 4. 2026-07-29 — First absolute comparison against DESI DR1 (`compare_to_desi.py`)

Everything above validates the pipeline against *itself*: `regress_sigmas.py`
pins the numbers across a dependency upgrade (that is its stated trigger — not
repo edits), and `validate_forecast.py` checks orderings, scaling laws and
damping sensitivity. None of it can say whether the absolute σ are right.

A Fisher σ has exactly two ingredients — the covariance C and the derivatives
∂P/∂θ — so `compare_to_desi.py` compares each against the DESI DR1 full-shape
products under `~/data/desi/bao_dr1/likelihoods/`. Our klim (0.02, 0.2, 0.005)
× ells (0, 2) is **exactly** DESI's bins 4..39, so nothing is interpolated.
Rows match on `k_edges`, never on centers: DESI stores mode-weighted effective
centers (0.0227 for the 0.020–0.025 bin).

`core.py` additions used by the comparison — `n_eff`/`nbar_comoving`/
`V_survey` in the return dict, and `cov_override` — leave every existing
number untouched (193/193 shared arrays bit-identical to
`golden_4cfd6bec.npz`).

**Sound:** inverting our own covariance through the Gaussian formula returns a
*flat* effective volume 4.94e9 against `V_survey` = 5.18e9 (5%, no k-trend).
The covariance engine does exactly what it claims.

**Finding 1 — the theory model breaks down over the upper half of the fit
band.** LRG2, ours/DESI-measured:

| k | P₀ | P₂ |
|---|---|---|
| 0.023 | 1.285 | 0.932 |
| 0.103 | 1.019 | 0.528 |
| 0.143 | 0.880 | 0.171 |
| 0.183 | 0.658 | **−0.312** |

The Kaiser quadrupole **goes negative above k ≈ 0.16** where DESI measures
≈ +2000. Kaiser × Gaussian FoG cannot hold to k = 0.2. The quadrupole carries
the AP and RSD information, so σ(qap) and σ(f_sigmar) are built from
derivatives of a model that has failed over roughly half the band. Part of the
low-k P₀ excess is window convolution (DESI's spectra are convolved, ours are
not) — but the window does not produce a sign flip.

**Finding 2 — our covariance is ≈1.95× DESI's EZmock** (BGS 1.32, LRG1 2.03,
LRG2 1.98, ELG2 1.95, QSO 1.92). Note the sign: Gaussian+SSC comes out
*looser*, not tighter, than a covariance containing the full non-Gaussian
term. It decomposes cleanly — the (P + P_shot)² amplitude error accounts for
**all** of the k-dependence, leaving a **flat 1.72 with no k-trend**, i.e. a
normalization/volume factor. Four tracers of very different density landing at
~1.95 indicates a common cause, not per-tracer physics.
LRG3_ELG1 reads 0.40 and is **excluded**: DESI's full-shape 0.8–1.1 bin is
LRG-only while ours is the combined LRG+ELG1 BAO bin.

**Finding 3 — n_eff is 23% low**: ours 1.465e-4 vs DESI's measured 1.912e-4
(P_shot 6825 vs 5229). Caveat: DESI's FKP weights use a fixed P₀ while our
n_eff is V_eff-matched to the actual P_g, so the definitions are not
identical — but it is the same quantity in the covariance's role.

**Where the σ actually come from.** Substituting DESI's covariance into our
Fisher moves the σ by only 7–20% (qiso 1.074, qap 1.095, f_sigmar 1.061, m
1.197) — far less than the √2 a 2× covariance naively implies, because DESI's
larger off-diagonal correlations (⟨|corr|⟩ 0.070 vs our 0.012) remove the
information their smaller diagonal adds back. **The covariance is not the
dominant lever on σ; the derivatives are.** Effort belongs on Finding 1.

**Open — the `area` convention.** `area = 14000` deg² is a code default
inherited from `bao/core.py` (the DESI 5-year footprint) used with DR1 counts;
`desi_data.csv` carries no area column. It is the obvious suspect for the flat
1.72, but **the sign is wrong**: 14000 exceeds DESI DR1's actual footprint, so
our volume is too *large*, which makes our covariance *smaller*. Correcting
area alone widens the gap to ~4×. Not changed pending analysis — and it is not
shapefit-specific, since `bao/core.py` carries the same default and lands at a
uniform 0.72–0.80× DESI, which an over-large volume would also produce.

Cheapest next test for Finding 1: refit at `kmax = 0.10` instead of 0.20. If
the σ barely move, the broken high-k region was contributing little
information and the labels are safer than they look. Otherwise the
velocileptors swap (already pluggable via `theory_cls`) is a prerequisite for
trustworthy labels, not a refinement.

Still missing for a full absolute check: DESI's **recorded** per-tracer
compressed values and their σ (qiso, qap, f_sigmar, m). Only the data bundles
and covariances are local — and only LRG2 has a full bundle. The rest needs the
`dr1_full-shape-bao-clustering v1.0` VAC.

## 5. 2026-07-29 — The negative quadrupole is our damping, not Kaiser

§4 attributed the P₂ sign flip to Kaiser breaking down at high k. That was
wrong, and the correction matters because it makes the problem fixable without
swapping the theory. **Bare Kaiser gives a positive, well-behaved quadrupole**
(P₂ = 2645, 2185, 1986 at k = 0.16, 0.18, 0.195). The sign flip comes from the
damping parameters *we* supply.

`KaiserPowerSpectrumMultipoles.calculate` (desilike `full_shape.py:492-497`)
applies

    damping = exp(-k²(σ∥²μ² + σ⊥²(1-μ²))/2)

to the **entire** `pktable`, not to the wiggle component. §1 fed it
`sigmapar = sqrt(Σ∥_pre² + σ_FoG²)` and `sigmaper = Σ⊥_pre`, i.e. the BAO
*de-wiggling* scales. For LRG2 that is σ∥ = 8.18, σ⊥ = 4.28 Mpc/h.

Two things are wrong with that:

1. **Σ∥/Σ⊥ do not belong here at all.** They describe smearing of the BAO
   *feature* by large-scale displacements. In a BAO template the damping
   multiplies only the oscillatory part (`bao.py:126,138` — same algebra,
   applied to the wiggles). Applied to the full spectrum it suppresses the
   broadband, which no physics asks for.
2. **σ⊥ should be 0.** Finger-of-God suppression is purely line-of-sight; a
   transverse Gaussian damping suppresses the monopole isotropically for no
   reason.

Measured effect on the LRG2 quadrupole (DESI = measured, window-convolved):

| k | as-built | no damping | DESI |
|---|---|---|---|
| 0.0225 | 32726 | 33765 | 35129 |
| 0.0975 | 4216 | 8369 | 7417 |
| 0.1475 | 334 | 4761 | 3196 |
| 0.1975 | **−813** | 2927 | 1311 |

The truth sits between the two: real FoG does suppress, but the as-built value
over-damps by enough to flip the sign above k ≈ 0.155, and undershoots P₀ by 34%
at k = 0.18. The indicated fix is `sigmapar = σ_FoG`, `sigmaper = 0` — a removal
of an incorrectly-applied term, not a tuned parameter.

**And the broken region is informative** (`validate_forecast.py --check kmax`,
new). Mean σ inflation from truncating the fit band, vs kmax = 0.20:

| kmax | LRG2 | QSO |
|---|---|---|
| 0.100 | 2.56× | 1.75× |
| 0.150 | 1.23× | 1.11× |
| 0.200 | 1.00× | 1.00× |

P₂ crosses zero at k = 0.156 (LRG2) and 0.142 (QSO), so 24% and 32% of the band
sits past it, and truncating at 0.15 still costs 11–23%. The labels do depend on
the region where the model is misbehaving. This is not a "restrict kmax and move
on" situation.

**Not changed pending a decision.** Fixing the damping alters every training
label and invalidates `golden_4cfd6bec.npz`; §1 recorded the quadrature choice
deliberately, so it is reversed on purpose or not at all. Note the direction:
over-damping *loses* high-k information, so correcting it should tighten σ
further and widen the gap to DESI's published values — the covariance and
damping errors are currently partially cancelling, which is exactly the §33r
failure mode.

**velocileptors status.** REPT is the honest long-term theory (DESI's baseline
is `reptvelocileptors`) and `theory_cls` already accepts it, but it is blocked:
velocileptors 2.3 calls `np.trapezoid`, which is numpy 2.0's rename of
`np.trapz`, and this env is pinned at numpy 1.26.4 for the frozen desilike
`4cfd6bec` / cosmoprimo `1b100803`. Two call sites
(`velocileptors/Utils/qfuncfft.py:181`, `LPT/gaussian_streaming_model_fftw.py:150`).
Measured with a local shim: REPT costs **0.267 s/call vs Kaiser's 0.001 s**
(~270×) with 11 varied nuisances instead of 6, and gives positive high-k P₂.
Pin velocileptors to a numpy-1.x-compatible version rather than upgrading numpy
(which would invalidate the regression baseline) or patching site-packages.

## 6. 2026-07-29 — Damping fixed: `sigmapar = σ_FoG`, `sigmaper = 0`

Applied the §5 fix. `params` now passes the Finger-of-God dispersion alone as
the line-of-sight damping and **zero** transverse damping; the pre-recon BAO
scales Σ∥/Σ⊥ no longer enter the broadband (they are still computed, and still
recorded in the footprint attrs, as diagnostics). `float_sigma_damp` now floats
only `sigmapar` — `sigmaper` is not an uncertain quantity but an absent one, and
floating a physically-zero parameter opens a marginalization direction that
removes real information.

**The quadrupole is positive everywhere.** LRG2 vs DESI measured:

| k | P₂ before | P₂ after | DESI | P₀ ratio before | P₀ ratio after |
|---|---|---|---|---|---|
| 0.0225 | 32726 | 33738 | 35129 | 1.285 | 1.297 |
| 0.1025 | 4216 | 7553 | 6700 | 1.019 | 1.231 |
| 0.1625 | −187 | 3675 | 2319 | 0.736 | 1.170 |
| 0.1825 | −611 | 3067 | 1961 | 0.658 | 1.174 |

The important change is not the sign but the **shape**: the P₀ ratio went from a
2× swing across the band (1.285 → 0.658) to nearly flat (median 1.250, range
1.144–1.353). A flat offset is what a window-convolution difference plus a
modest amplitude offset looks like; the running ratio was a genuine shape error.
The covariance k-trend likewise flattened, 0.63 → 0.89.

Regression partition (`golden_4cfd6bec.npz` vs a fresh LRG2 dump) came out
exactly as designed: **73 damping-independent arrays unchanged, 120
damping-dependent arrays moved, zero exceptions.** Nothing leaked into `z_eff`,
`f_sigmar_fid`, `m_fid`, the observable grid or the mean pipeline.

New fiducial table (DESI fiducial cosmology, DR1 passed counts):

| tracer | z_eff | σ(qiso) | σ(qap) | σ(f_sigmar) | σ(m) | σ(fsr)/fsr |
|---|---|---|---|---|---|---|
| BGS       | 0.292 | 0.0119 | 0.0351 | 0.0395 | 0.0391 | 8.3% |
| LRG1      | 0.508 | 0.0080 | 0.0240 | 0.0313 | 0.0275 | 6.6% |
| LRG2      | 0.704 | 0.0066 | 0.0196 | 0.0251 | 0.0223 | 5.4% |
| LRG3_ELG1 | 0.945 | 0.0060 | 0.0172 | 0.0148 | 0.0179 | 3.4% |
| ELG2      | 1.303 | 0.0097 | 0.0254 | 0.0170 | 0.0213 | 4.3% |
| QSO       | 1.343 | 0.0152 | 0.0434 | 0.0280 | 0.0269 | 7.1% |

All σ tightened 9–19% (LRG2: qiso 0.00769 → 0.00658, m 0.02762 → 0.02231), as
§5 predicted — over-damping was destroying high-k information. ρ(qap, f_sigmar)
≈ −0.73…−0.80 still, and ρ(qap, m) collapsed to ≈ 0, which is sensible: with no
transverse damping there is no longer a spurious isotropic suppression coupling
the AP ratio to the shape slope.

**Two things remain open, and they now point in the same direction.**

1. Our P is ~1.25× DESI's *measured* multipoles, near-uniformly. DESI's spectra
   are window-convolved and ours are not, and the bundle ships the 72×1050
   window matrix — so this can be settled properly by convolving our theory
   rather than argued about. That is the next step.
2. The covariance excess grew from 1.98× to 2.92× (expected: C ∝ (P+P_shot)²,
   and P is no longer suppressed) and is now nearly flat in k, i.e. clearly a
   normalization rather than a shape problem. With the shape error removed, the
   flat factor is the whole story, and 1 may well explain part of it.

Because §5's prediction held — the σ tightened, widening the gap to DESI — the
earlier apparent agreement with DESI's 4–10% band was partly two errors
cancelling. The current table is *more* correct and looks *less* reassuring.
That is the expected direction of travel, not a regression.

## 7. 2026-07-29 — Window convolution: settles one gap, not the other

`compare_to_desi.py --check window` applies DESI's window matrix to our theory
and our covariance, following the precedent already in production on the BAO
side: `bao/config_space.py:416` computes `C = W @ C_theory @ W.T` for the
correlation pipeline, justified at `config_space.py:399-400` because W is
"computed from the RANDOM catalog — geometry, not data". That is what
distinguishes it from the rejected data-derived rescalings: a randoms-derived
window describes the survey mask, not the measured clustering. It is also
frame-fixed there, held at the fiducial frame together with FKP volume/n̄.

Neither Fourier path has ever had one — `grep` finds nothing in
`bao/fourier_space.py`, and `bao/core.py` carries only
`kmin_window = 2π/L_survey`, commented as "a simplified approximation to the
full DESI window-function". shapefit inherited that. So the missing window is an
**inherited asymmetry between the config-space and Fourier lineages**, not a
policy choice.

W for LRG2 is 72 × 1050: 72 measured points out, and a theory side of ells
(0, 2, 4) × 349 k over [0.001, 0.349] plus 3 rotation/photo systematic columns
we zero. The ell=4 input matters — the window leaks hexadecapole power into the
measured monopole and quadrupole, so the convolution needs a multipole our
forecast does not otherwise compute.

**Engine control, run as part of the check and not optional.** The windowed
covariance is built with `bao/fkp_analytic_cov.py` (the theory grid needs ells
(0,2,4) at dk = 0.001 down to k = 0.001, outside what the desilike observable
path is built for), while the unwindowed one comes from desilike's
`ObservablesCovarianceMatrix`. A naive before/after would conflate the window
with the engine swap. Running the analytic engine on the observable grid with no
window: **median ratio 0.989, range [0.909, 1.030]** against desilike+SSC. The
engines agree to ~1%, so the window numbers below are the window.

**Result 1 — the window does NOT explain the theory amplitude offset.**

    P0 median ratio vs DESI measured:  raw 1.250  ->  convolved 1.286

It gets marginally *worse*. The reason is that DESI's baseline uses a **rotated**
window (`wmatrix='rotated'` in the KP fit config), which is constructed to be
compact and near-diagonal precisely so it barely redistributes the mean. So the
~25-29% excess in our P₀ is a **genuine amplitude discrepancy** — b₁, n_eff or
growth — and not a comparison artifact. Combined with §4's finding that our
n_eff is 23% low (P_shot 30% high), the b₁/n_eff normalization is now the prime
suspect, and it is the same normalization that sets the covariance.

**Result 2 — the window dominates the covariance, and overshoots.**

| | diag ratio vs DESI | mean \|off-diag corr\| |
|---|---|---|
| ours, unwindowed | 1.930 | 0.016 |
| ours, windowed | **0.489** | 0.049 |
| DESI | 1.000 | 0.095 |

Applying the window moves us from 2× too large to 2× too small, and closes
about half the off-diagonal correlation deficit. Direction is now physically
sensible — a Gaussian covariance *should* fall below an EZmock covariance
carrying the non-Gaussian term — and the θ-cut in the bundle product removes
modes, inflating DESI's side further. But a factor 2 is larger than the BAO
experience (config/bundle 0.66-0.88, `project_gaussian_xi_cov_findings`).

Note the comparison baseline differs between checks: §4/§6 quote the **plain**
covariance file (2.92× after the damping fix), this section the **bundle's**
rotated+θ-cut covariance (1.93× unwindowed). Different DESI products, not a
changed result.

**What this establishes.** The window is a first-order effect on the covariance
that shapefit omits entirely, so the Fourier path is missing a term the
config-space path has had in production all along. That is a real modelling gap,
not a comparison detail. It does not by itself close the gap — it overshoots —
which means there is a second normalization issue, and Result 1 says the same
thing from the theory side.

**Open, and now sharpened to one question:** an amplitude/normalization error
common to the theory and the covariance, ~1.25× in P and ~2× in C (C ∝ P², so
1.25² ≈ 1.56 of the 2× would follow from the P offset alone). n_eff being 23%
low is the leading candidate, and `area = 14000` deg² — the DESI 5-year
footprint used with DR1 counts — remains an unexamined geometry input feeding
both. `fkp_analytic_cov`'s `P_FKP = 1e4` default matches DESI's LRG FKP weight
choice, but would need per-tracer values beyond LRG2.

## 8. 2026-07-29 — DR1 area is 7500 deg², not 14000

`shapefit` defaulted to `area = 14000.0`, inherited from `bao/core.py`. The repo
already had an explicit convention saying that is wrong for DR1 —
`bao/mcmc.py:66`:

    _DATASET_AREAS = {"dr1": 7500.0, "dr2": 14000.0}

and it is honoured everywhere the production BAO code touches DR1:
`bao/config_space.py:56` (`_AREA = 7500`, the config-space σ-triplet driver),
`bao/desi_reference.py:33`, and `bao/plot_nz_cov_scaling.py:51` (commented
"DR1 footprint (7500)"). Only the Fourier lineage carries 14000, so a DR1-only
pipeline was forecasting DR1 galaxy counts spread over the **DR2** footprint —
nearly twice the sky.

Fixed (completed in §9): `core.DATASET_AREAS` drives the
`build_shapefit_likelihood` and `run_fisher` defaults, and
`generate_covar_data.py --area` now defaults to `None` and resolves from
`--dataset` (printing which footprint it used) rather than hardcoding.

Effect on LRG2 at the fiducial:

| | area 14000 | area 7500 |
|---|---|---|
| b1 | 2.4178 | 2.1705 |
| V_survey | 5.181e9 | 2.775e9 |
| n_eff | 1.465e-4 | 2.734e-4 |
| **P₀ / DESI measured** | **1.250** | **1.032** |

The theory amplitude discrepancy is gone. Larger area at fixed N depresses
n̄ = N/V, and the HOD responds by raising b1 for the rarer sample; since P ∝ b1²,
a 11% b1 error is a 25% power error. Landing at 1.032 is strong independent
evidence that 7500 is the right footprint — a wrong area would not put P₀ on top
of DESI's measured monopole.

New fiducial table (all σ loosened 6–27%, as expected from the smaller volume):

| tracer | z_eff | σ(qiso) | σ(qap) | σ(f_sigmar) | σ(m) | σ(fsr)/fsr |
|---|---|---|---|---|---|---|
| BGS       | 0.292 | 0.0140 | 0.0419 | 0.0448 | 0.0494 | 9.5% |
| LRG1      | 0.508 | 0.0097 | 0.0291 | 0.0356 | 0.0350 | 7.5% |
| LRG2      | 0.704 | 0.0079 | 0.0237 | 0.0285 | 0.0284 | 6.2% |
| LRG3_ELG1 | 0.945 | 0.0066 | 0.0194 | 0.0164 | 0.0217 | 3.7% |
| ELG2      | 1.303 | 0.0099 | 0.0264 | 0.0167 | 0.0235 | 4.2% |
| QSO       | 1.343 | 0.0146 | 0.0417 | 0.0253 | 0.0272 | 6.4% |

**§7's "one common normalization" hypothesis was wrong.** The area fix closed
the theory gap and left the covariance essentially untouched: unwindowed
1.93 → 2.05, windowed 0.489 → 0.512 against the bundle covariance. The reason is
cancellation — halving the area halves V (raising the covariance) but doubles n̄
(lowering the shot-noise term), and the smaller b1 lowers P as well. These are
two independent problems, not one.

**What remains, in order.**

1. **Covariance is ~2× too small after windowing** (0.512). The direction is now
   physically sensible — an analytic Gaussian *should* fall below an EZmock
   covariance carrying the non-Gaussian term, and the bundle's θ-cut removes
   modes, inflating DESI's side — but a factor 2 exceeds the BAO experience
   (config/bundle 0.66–0.88, `project_gaussian_xi_cov_findings`). Off-diagonal
   correlation is also still short: 0.051 windowed vs DESI's 0.095.
2. **n_eff now overshoots the other way.** P_shot ours 3657 vs DESI's measured
   5229, a ratio of 0.699 (it was 1.305 at area 14000). Our sample is ~43% too
   dense, which *suppresses* the shot term and is a live candidate for item 1.
   Caveat as in §4: DESI's FKP weights use a fixed P₀ = 1e4 and include the
   random-catalog term, while our n_eff is V_eff-matched to the actual P_g, so
   the two are not the same functional and need not agree exactly.
3. **P₂ is over-predicted at high k** — 1.32× at k = 0.12 rising to 1.91× at
   k = 0.198. This is Kaiser without EFT counterterms and is a genuine model
   limitation rather than a bug; it is the argument for REPT (blocked on the
   numpy pin, §5), not something to tune.

The Fourier path in `bao/core.py` carries the same `area = 14000.0` default and
was **not** touched here — it is regression-frozen, and config-space is the
production BAO driver. Worth checking separately whether anything still consumes
the BAO Fourier path for DR1.

## 9. 2026-07-29 — Area is now DERIVED from the dataset, not a frozen default

§8's fix was incomplete. It replaced one hardcoded number with another
(`_DEFAULT_AREA = DATASET_AREAS["dr1"]`) and only `generate_covar_data.py`
actually resolved the footprint from `--dataset`. Three places still pinned
14000, and one of them mattered a lot:

- `generate_mean_data.py:103` — `--area` still defaulted to 14000, so the whole
  **mean** pipeline was still computing z_eff volume weights on the DR2
  footprint.
- `regress_sigmas.py:68` — `_AREA = 14000.0`, pinned independently of `core.py`.
  The regression harness would have gone on validating the DR2 footprint
  *after* the pipeline was corrected — i.e. the one tool whose job is to catch
  configuration drift was itself the source of it.
- `build_shapefit_likelihood` / `run_fisher` took no `dataset` at all, so the
  dataset→area relationship was not encoded anywhere in the library; it was a
  constant that happened to be right for DR1.

Now:

    core.dataset_area(dataset) -> DATASET_AREAS[dataset], raising on unknown

`build_shapefit_likelihood(area=None, dataset="dr1")` and `run_fisher(...)`
resolve `area = float(area) if area is not None else dataset_area(dataset)`, so
an explicit override still wins but there is no frozen default to inherit. Both
generators default `--area` to `None` and resolve from `--dataset`.
`regress_sigmas._AREA` and `compare_to_desi`'s analytic-covariance helpers now
call `dataset_area("dr1")` rather than carrying their own copy.

Verified end to end:

    dataset_area dr1 = 7500.0 | dr2 = 14000.0
    regress_sigmas._AREA = 7500.0
    dataset_area('dr3') -> ValueError: No footprint area for dataset 'dr3'
    run_fisher default (dr1) : sigma_qiso=0.00787  sigma_m=0.02836
    run_fisher dataset='dr2' : sigma_qiso=0.00658  sigma_m=0.02231

The dr2 line reproduces the old (wrong-for-DR1) numbers exactly, which confirms
the only thing §8 changed was the footprint, and that DR2 forecasts will now get
the right area for free when shapefit is extended past DR1.

Lesson worth keeping: the original bug was a default constant carried into a
context where it did not apply, and the first fix repeated the same pattern one
level down. The dataset is the input; the area is a function of it.

## 10. 2026-07-29 — P_shot is NOT the covariance bug (retracts §8's lead)

§8 named the n_eff overshoot as the leading candidate for the remaining
covariance deficit. That was wrong, and the test is cheap enough that it should
have been run before the claim.

DESI's shot noise is pypower's `shotnoise_nonorm / wnorm`, i.e. the FKP
estimator's S/A = ∫dV n̄w² / ∫dV n̄²w² with w = 1/(1 + n̄P_FKP) — an n̄w²-weighted
mean of 1/n̄, not 1/n̄ anywhere. In `fkp_analytic_cov`'s notation that is
**I12/I22**, computable from the very slices the config-space pipeline uses.

LRG2, area 7500, P_FKP = 1e4:

| method | P_shot | vs DESI |
|---|---|---|
| DESI's own formula I12/I22 (config-space machinery) | 3598 | 0.688 |
| volume-weighted 1/⟨n⟩ | 3595 | 0.688 |
| shapefit's Brent n_eff collapse | 3657 | 0.699 |
| **DESI measured** | **5229** | 1.000 |

**The three reductions agree to 2%.** Two consequences:

1. The Brent V_eff→n_eff collapse is not lossy in any way that matters. It
   reproduces DESI's own functional on the same inputs.
2. **`bao/config_space.py` carries the identical offset** — the first row was
   computed with `fkp_analytic_cov._fkp_integrals` at config-space's own
   `_AREA = 7500` via the shared `load_nz_slices`. So this is a property of the
   shared n(z) inputs, not a shapefit defect. Since config-space is the
   validated production driver, an offset it also carries is not the bug.

The likelier explanation is that DESI's measured value is not the same quantity:
`num_shotnoise` sums w²_tot over data plus α²-scaled randoms, with completeness
weights inside w_tot. Both inflate it relative to ∫dV n̄w² from a smooth n(z),
and both are absent from our side by construction. Not measured here, so not
claimed as the full explanation — only as the right order.

**Loose end, flagged not resolved.** P_shot ∝ area, so matching 5229 would want
an effective area of ~10900 deg² (7500 × 5229/3598 = 10900; 14000 × 5229/6713 =
10905 — consistent from either end). But §8's theory-amplitude test independently
pinned 7500 through the HOD b₁, landing P₀/DESI at 1.032. Those point at
different areas. P₀ is a direct comparison against DESI's measured monopole while
P_shot compares across a known weighting-convention mismatch, so P₀ is the one to
trust — but this is unresolved.

**Where that leaves the covariance.** Back to unexplained, but better posed:
config-space sits at 0.66–0.88 against DESI's covariance
(`project_gaussian_xi_cov_findings`), the same direction as our windowed 0.512.
So part of the deficit is the known Gaussian-vs-non-Gaussian shortfall shared
with the validated pipeline, and only the excess beyond ~0.7 needs its own
explanation.

## 11. 2026-07-29 — Correction: velocileptors is NOT blocked

§5 reported the REPT swap as blocked because velocileptors 2.3 calls
`np.trapezoid` (numpy 2.0's rename of `np.trapz`) against a numpy-1.26.4 pin.
That is wrong. `bao/core.py:27-29` already installs the shim, with a comment
naming velocileptors as the reason:

    # velocileptors uses np.trapezoid (numpy >= 2.0); shim for numpy 1.x.
    if not hasattr(np, 'trapezoid'):
        np.trapezoid = np.trapz

The §5 probe failed only because it was a standalone script that never imported
`bao_core`. Re-run inside the pipeline's own import context, REPT builds and
evaluates with no manual shim, returning a positive high-k quadrupole
(P₂ = 4196, 3629 at k = 0.16, 0.195).

So REPT is available now. The real cost is the measured one: **0.267 s/call vs
Kaiser's 0.001 s** with 11 varied nuisances instead of 6, which is a generation
-budget question, not an environment blocker.

Separately, this surfaced a latent fragility: `shapefit/core.py` calls
`np.trapezoid` at module level (line 273) and only worked because importing
`bao_core` above it patched numpy globally. Any reordering or deferral of that
import would have broken shapefit at import time. It now guards locally instead
of relying on another module's side effect.

## 12. 2026-07-29 — Mean pipeline validated (`validate_mean.py`)

The mean pipeline's only prior validation was the fiducial identity — at the
DESI fiducial the extractor returns qiso = qap = 1. That holds **by
construction** and proves nothing, which is why the two bugs this pipeline has
actually suffered (`w0_fde` never reaching cosmoprimo; an Ω_m that dropped the
neutrino density) both survived it: at the fiducial there is nothing to map
wrongly. `validate_mean.py` targets the mapping and the compression separately,
over an 11-point cosmology grid.

**1. Cosmology mapping round trip — 11/11 exact.** Build the cosmology our
mapping produces, read the parameters back out of cosmoprimo, compare to what we
asked for. Worst relative delta 7e-7 (CLASS's own precision), including
`omega_cdm` reconstructed via Ω_m — the quantity where the neutrino density was
previously dropped — and `w0_fld`/`wa_fld`, the `w0_fde` failure mode. Note
cosmoprimo exposes `Omega0_*` and no `omega_cdm`, so physical densities are
recovered as `Omega0_x · h²`.

**2. qiso / qap vs distances computed directly — agree to 1e-7 and 1e-11.**
Genuinely independent: qiso and qap are pure background quantities, so this is a
second implementation rather than a paraphrase. The qiso residual is CLASS
interpolation noise.

**3. f_sigmar / m vs a transcription of the extractor's definitions — 5e-6 to
1.4e-4.** Cross-implementation, not independent: it re-derives desilike's own
formulas from cosmoprimo primitives, so it validates our *usage* (z, with_now,
fiducial, mapping) and not the formulas. Largest residuals sit at the
cosmologies furthest from fiducial in shape, consistent with de-wiggling plus
a two-point finite difference.

Two convention traps were caught while writing the check, both in the check
rather than the pipeline, and both worth recording because they are easy to
repeat:

- `qap = DH_over_DM / fid`, **not** DM/DH. An inverted qap shows up as exact
  reciprocals, which is a recognisable signature.
- desilike's `DH = (c/1e3)/(100·efunc(z))` and `DM = comoving_angular_distance`
  are **already Mpc/h**, as is `rs_drag` (99.08 at the fiducial). Adding explicit
  `·h` factors cancels in DM/r_d but leaves a spurious 1/h in DH/r_d — so it
  corrupts only the rows where h is varied, and looks like a physics
  disagreement rather than a units bug.

**4. covar-vs-mean fiducials: a definitional difference, not an error.** The
covar template sets `fiducial=theta_cosmo`, so s = r_d(θ)/r_d(fid) = 1 and it
evaluates the ShapeFit slope at kp = 0.03 exactly. The mean extractor keeps the
DESI fiducial, so s ≠ 1 and it evaluates at kp/s. **The two report the slope at
different pivots.** Exactly the rows that move r_d disagree (lowOc 11%, highOc
22%, lowh 21%, highh 19%, lowob 2.7%) while those that do not (lowA, highA,
lowns, highns, w0wa) agree to ~1e-4. The sign confirms the mechanism: lower
ω_cdm raises the sound horizon, s > 1, smaller pivot, less negative slope
(−0.864 vs −0.959).

Consequence for bedcosmo, flagged not fixed: the mean pipeline supplies the
central value of m in the DESI-fiducial convention while the covar pipeline
supplies σ(m) in θ's own convention. σ(m) is the error on a shape slope and is
only weakly pivot-dependent, so pairing them is approximately consistent — but
it is an approximation nobody has quantified, and it should be before the two
emulators are combined in a likelihood.

**Verdict: the mean pipeline is sound.** The mapping is exact, the background
compression is exact, and the shape compression reproduces to 1e-4. Nothing here
blocks training the mean emulator.

## 13. 2026-07-29 — External anchor: Lai et al. (arXiv:2404.07283)

The DESI KP5 ShapeFit-vs-Full-Modelling paper (Lai et al., PyBird) gives the
first external reference for our σ that does not require the DR1 VAC. It is a
better match to our setup than the DR1 data paper in three ways: **cubic boxes,
so no window** (we have none either); **kmax = 0.20**, our fit range; and the
template cosmology set to the truth, so α⊥ = α∥ = rA = 1 — *the same convention
as our covar pipeline* (`fiducial=theta_cosmo`).

Reported at kmax = 0.20, single-box covariance 8 (Gpc/h)³:

| tracer | σ(α⊥) | σ(α∥) | σ(rA) | σ(m) |
|---|---|---|---|---|
| LRG z=0.8 | ~0.86% | ~1.75% | ~4.8% | ~0.029 |
| ELG z=1.1 | ~0.79% | ~1.6% | ~3.2% | ~0.033 |
| QSO z=1.4 | ~1.6% | ~2.6% | ~6.4% | ~0.037 |

Our LRG2 has V = 2.775 (Gpc/h)³, so σ ∝ 1/√V gives √(8/2.775) = 1.70. Converting
their basis approximately (qiso = α∥^⅓ α⊥^⅔, qap = α∥/α⊥):

| | ours | Lai, rescaled | ratio |
|---|---|---|---|
| σ(qiso) | 0.0079 | ~0.0136 | 0.58 |
| σ(qap) | 0.0237 | ~0.033 | 0.72 |
| σ(f_sigmar)/f_sigmar | 6.2% | ~8.2% | 0.76 |
| σ(m) | 0.0284 | ~0.049 | 0.58 |

**0.58–0.76×**, the same direction and rough size as the BAO pipeline's 0.72–0.80
against DESI. Qualitative only: their LRG is z = 0.8 at a cubic-box number
density rather than DR1 LRG2's, the intervals are asymmetric MCMC quantiles
symmetrised here, and volume rescaling wrongly assumes the shot-noise term scales
with V.

**This reframes REPT, and the reframing is the point.** PyBird marginalizes a
full EFT counterterm and stochastic set. Our Kaiser varies **6** parameters
(qiso, qap, dm, df, b1, sn0); REPT varies **11** (+b2p, bsp, alpha0p, alpha2p,
sn2p). Marginalizing more nuisances loosens σ, and that is plausibly most of the
0.58–0.76 gap — more than the covariance normalization is worth.

So the theory choice is not a cosmetic repair of the high-k quadrupole (§5, §6).
**The nuisance count is a first-order effect on σ itself**, which is precisely
the quantity the emulator exists to deliver for experimental design. A Kaiser
forecast will systematically under-report errors regardless of how well the
covariance is fixed. Combined with §11 (REPT is not blocked — the shim already
exists) and its measured 0.267 s/call, this is arguably now the highest-leverage
remaining item, ahead of the covariance normalization.

Caveat in the other direction, for honesty: some of the gap is real physics we
should NOT close. A Fisher forecast at the truth is optimistic relative to an
MCMC posterior with prior volume effects, and the BAO pipeline already
established that Fisher under-predicts MCMC for a simpler likelihood. Do not
tune nuisance choices to close the ratio — the §33r error-cancellation lesson.

## 14. 2026-07-29 — REPT costs 1.6×, not 270×, and it closes the σ gap

Measured end to end on LRG2 at the fiducial, DR1 counts (`theory_fiducial_params`
added to `core.py` so fiducial nuisances dispatch on the theory class):

| | build | Fisher | total | varied |
|---|---|---|---|---|
| Kaiser | 3.62 s | 3.75 s | **7.37 s** | 7 |
| REPT | 5.34 s | 6.22 s | **11.55 s** | 11 |

**1.57× per sample.** The 270× in §5/§11 was the per-theory-call ratio (0.267 s
vs 0.001 s) and was badly misleading as a budget number: a sample is dominated
by CLASS and the covariance build, not by theory calls. Generation cost is not a
constraint on this decision.

The σ move much further than the runtime:

| | Kaiser | REPT | ratio |
|---|---|---|---|
| σ(qiso) | 0.00787 | 0.01363 | 1.73 |
| σ(qap) | 0.02370 | 0.04504 | 1.90 |
| σ(f_sigmar) | 0.02854 | 0.04641 | 1.63 |
| σ(m) | 0.02836 | 0.06025 | 2.12 |
| σ(fsr)/fsr | 6.17% | 10.03% | 1.63 |

Against the §13 anchor (Lai et al., rescaled to our volume):

| | Kaiser vs Lai | REPT vs Lai |
|---|---|---|
| σ(qiso) | 0.58 | **1.00** |
| σ(qap) | 0.72 | 1.36 |
| σ(f_sigmar)/fsr | 0.76 | 1.22 |
| σ(m) | 0.58 | 1.23 |

σ(qiso) lands on 0.01363 against Lai's rescaled 0.0136. **This confirms §13: the
nuisance count, not the covariance, was the dominant cause of the σ deficit.**
Kaiser under-reports the errors by 1.6–2.1×. For a pipeline whose whole output
is σ feeding an experimental-design likelihood, that is the largest error this
validation has found — bigger than the damping bug (§5) and bigger than the
footprint bug (§8).

Coming out 1.2–1.4× *looser* than Lai on three of four is unexplained and left
untuned. Candidates: §13's crude α⊥/α∥ → qiso/qap conversion ignores their
correlation; their LRG is z = 0.8 at a cubic-box density, not DR1 LRG2's; and
every counterterm sits at its desilike prior centre rather than an HOD-informed
value.

`theory_fiducial_params` raises for an unrecognised theory instead of falling
back. Deliberate: an under-parameterised forecast does not error, it silently
marginalises over too little and returns σ that are too tight — exactly the
failure this section documents.

Kaiser is behaviour-preserved by the refactor: σ = 0.00787 / 0.02370 / 0.02854 /
0.02836 reproduces §8 exactly.

## 15. 2026-07-29 — DESI's recorded ShapeFit constraints (`desi_reference.py`)

The reference this whole effort was missing. DESI 2024 V (arXiv:2411.12021)
Appendix A, "Datavectors and covariances for the compressed ShapeFit
parameters", publishes per-tracer 4-vectors and full 4×4 covariances for all six
DR1 bins, in **both** ShapeFit-alone (Eqs. A.1–A.12) and ShapeFit+BAO
(A.13–A.24) variants. Transcribed into `shapefit/desi_reference.py` — the
full-shape analogue of `bao/desi_reference.py`.

Obtained by downloading the PDF and running `pdftotext -layout`; every web
fetcher truncates around §4.4, well before the appendix. `data.desi.lbl.gov` was
simultaneously down ("power outage maintenance of the underlying Spin service at
NERSC"), so the VAC route was unavailable anyway — the paper turned out to be
the faster path and needs no NERSC access at all.

DESI reports `[D_V/r_d, D_H/D_M, f σ_s8, m+n]`, one division from our basis:
qiso = (D_V/r_d)/fid, qap = (D_H/D_M)/fid. Ratios leave correlations untouched,
so **the six rho targets compare with no conversion whatsoever** — which matters,
because nothing had ever validated them.

We use the **ShapeFit-alone** variant. The +BAO fits are tighter, particularly
on qiso, and comparing our pre-recon power-only forecast against them would
flatter us.

### LRG2, ours (REPT) vs DESI

| | ours | DESI | ratio |
|---|---|---|---|
| σ(qiso) | 0.0136 | 0.01762 | 0.77 |
| σ(qap) | 0.0450 | 0.05171 | 0.87 |
| σ(f_sigmar)/f_sigmar | 10.03% | 10.96% | 0.92 |
| σ(m) | 0.0602 | 0.06901 | 0.87 |

**0.77–0.92**, in the direction a Fisher forecast at the truth should sit
relative to an MCMC posterior carrying prior-volume effects, and comparable to
the BAO pipeline's 0.72–0.80.

### Correlations — first validation of 6 of the 10 targets

| | ours (REPT) | DESI | Kaiser |
|---|---|---|---|
| ρ(qiso,qap) | +0.269 | +0.239 | **−0.110** ✗ |
| ρ(qiso,f_sigmar) | +0.056 | −0.013 | +0.248 |
| ρ(qiso,m) | −0.169 | −0.330 | −0.373 |
| ρ(qap,f_sigmar) | −0.694 | −0.542 | −0.754 |
| ρ(qap,m) | −0.052 | −0.200 | +0.004 |
| ρ(f_sigmar,m) | +0.074 | +0.242 | **−0.244** ✗ |

**REPT reproduces five of six signs; Kaiser gets two backwards** — ρ(qiso,qap)
and ρ(f_sigmar,m), both of which are LARGE in DESI. REPT's one miss,
ρ(qiso,f_sigmar) at +0.056 vs −0.013, is a pair where both values are consistent
with zero. (An earlier draft of this section said "all six" — wrong; corrected,
and see §16 for the all-tracer picture, which is worse.) Independent of the σ
argument in §14, and it bears on the correlation targets specifically, which the
Lai comparison could not reach.

### Full DESI reference, in our target basis

| tracer | z_DESI | σ(qiso) | σ(qap) | σ(fsr)/fsr | σ(m) |
|---|---|---|---|---|---|
| BGS | 0.30 | 0.04656 | 0.09429 | 24.94% | 0.16724 |
| LRG1 | 0.51 | 0.01859 | 0.06023 | 12.51% | 0.06994 |
| LRG2 | 0.71 | 0.01762 | 0.05171 | 10.96% | 0.06901 |
| LRG3 | 0.92 | 0.01479 | 0.04771 | 11.20% | 0.05906 * |
| ELG2 | 1.32 | 0.02028 | 0.06821 | 9.93% | 0.06601 |
| QSO | 1.49 | 0.02135 | 0.05669 | 10.23% | 0.05125 |

`*` DESI's 0.8–1.1 bin is **LRG-only**; our LRG3_ELG1 is LRG+ELG1. Different
sample, different density — not comparable.

ρ(qap, f_sigmar) sits at −0.53 to −0.63 for every tracer, so the AP–RSD
degeneracy is a robust structural feature and a good target to reproduce. BGS is
an outlier throughout, and DESI flags why: its α_AP is prior-dominated, "highly
affected by the flat prior between 0.8 and 1.2", so its σ(qap) is a prior width
rather than a measurement.

**This answers the original question.** For LRG2 on the covar side, with REPT:
yes, we recover DESI's recorded ShapeFit errors to 0.77–0.92 and their
correlation structure with the right signs. With Kaiser we did not — 0.41–0.56
on the σ, and two correlations inverted.

## 16. 2026-07-29 — All six tracers vs DESI (`--check compressed`)

§15 read LRG2 off by hand. `compare_to_desi.py --check compressed [--theory
kaiser|rept]` now scores every tracer against `desi_reference.py`. LRG2 was
flattering.

**Transcription validated independently.** DESI's ShapeFit+BAO BGS entry
(Eq. A.13/A.14) gives D_V/r_d = 7.920703 ± 0.15489; `desi_data.csv`'s BAO-only
value is 7.925129 ± 0.15074 — 0.06% on the centre, 2.8% on σ. BAO dominates D_V,
so those should nearly coincide, and they do. Appendix A came across correctly.

σ ratios, ours (REPT) / DESI, ShapeFit-alone:

| tracer | qiso | qap | fsr/fsr | m |
|---|---|---|---|---|
| BGS | 0.59 | 0.93 | 0.67 | 0.68 |
| LRG1 | 0.97 | 0.98 | 1.03 | 1.07 |
| LRG2 | 0.77 | 0.87 | 0.91 | 0.87 |
| LRG3_ELG1 | 0.69 | 0.68 | 0.48 | 0.96 * |
| ELG2 | 0.64 | 0.55 | 0.54 | 0.87 |
| QSO | 0.79 | 0.83 | 0.73 | 0.99 |

`*` sample mismatch, not comparable (ours is LRG+ELG1, denser, hence tighter).

**LRG1 is essentially exact (0.97–1.07). Agreement then degrades with redshift**,
with ELG2 worst at 0.54–0.64. That is a trend across tracers, not scatter, and it
is the thing to chase next: a uniform offset would be a normalisation, a
z-dependent one is physics. Candidates: our z_eff being Fisher- rather than
volume-weighted (QSO 1.343 vs 1.484), the FoG/counterterm treatment at higher z,
and the n̄P regime differing most for the sparse high-z tracers.

**Correlations: 6 sign disagreements out of 36.** §15's "five of six" was LRG2
only. Most sit on pairs where DESI's own value is near zero (ρ(qiso,f_sigmar)
spans −0.03 to +0.15), so their sign carries no information. Two are
substantive: **ELG2 ρ(qiso,qap)** ours −0.08 vs DESI +0.17, and **QSO
ρ(f_sigmar,m)** ours −0.01 vs DESI +0.24.

Two systematic biases hold for *every* tracer:

- ρ(qap, f_sigmar) consistently **too strong**: ours −0.65…−0.73, DESI −0.53…−0.63
- ρ(f_sigmar, m) consistently **too weak**: ours +0.01…+0.07, DESI +0.23…+0.37

Structural, not noise, and they matter: ρ is 6 of the 10 emulator targets, and
bedcosmo assembles the 4×4 from them.

BGS remains a special case — DESI flags its α_AP as prior-dominated, so its
σ(qap) is a prior width and the 0.93 ratio there is not a physics result.

## 17. 2026-07-29 — Correction: σ(qiso)/σ(qap) denominators must be the fiducial

§15–§16 divided DESI's σ(D_V/r_d) and σ(D_H/D_M) by the **measured** central
value to get σ(qiso) and σ(qap), justified as a "~1% approximation". That
justification was asserted, not measured, and it is wrong.

qiso ≡ (D_V/r_d)/(D_V/r_d)_fid is a ratio to the FIDUCIAL, so
σ(qiso) = σ(D_V/r_d)/(D_V/r_d)_fid exactly. Measured/fiducial actually runs:

| tracer | D_V/r_d meas/fid | D_H/D_M meas/fid |
|---|---|---|
| BGS | 0.952 | 0.996 |
| LRG1 | 0.975 | 0.972 |
| LRG2 | 0.948 | 1.030 |
| LRG3 | 0.996 | 1.037 |
| ELG2 | 0.976 | 0.939 |
| QSO | 0.988 | 1.008 |

Up to 5–6%, not 1%. These are genuine DR1 deviations, not an error in the
fiducial: checked against `desi_data.csv`, our fiducial reproduces DESI's
published BAO to 1–2% for most quantities, with LRG1 D_H/r_d at 0.923 being
DR1's documented low point.

Using the measurement inflated DESI's σ and so deflated every ratio.
`desi_reference.fiducial_dv_dhdm(z)` now computes the fiducial from cosmoprimo
at DESI's z_eff, with desilike's BAOExtractor conventions.

Corrected ratios (ours REPT / DESI):

| tracer | qiso | qap | fsr/fsr | m |
|---|---|---|---|---|
| BGS | 0.62 | 0.94 | 0.67 | 0.68 |
| LRG1 | 0.99 | 1.01 | 1.03 | 1.07 |
| LRG2 | 0.82 | 0.85 | 0.91 | 0.87 |
| LRG3_ELG1 | 0.69 | 0.66 | 0.48 | 0.96 * |
| ELG2 | 0.65 | 0.58 | 0.54 | 0.87 |

Conclusions from §16 are unchanged: LRG1 essentially exact, agreement degrading
with redshift. Only the numbers shift, by up to 5%.

Correlations are unaffected — a ratio to a constant leaves ρ invariant, which is
why the ρ comparison needed no fiducial in the first place.

## 18. 2026-07-29 — Comparison plots (`comparison_plots.py`)

Modelled on `bao/comparison_plots.py`: positional subcommand, default `sigma`,
plus `rho`, `mean` and `all`. Reference throughout is `desi_reference.py`
(ShapeFit-alone). Outputs `shapefit_{sigma,rho,mean}_vs_desi.png`.

**`sigma`** — four stacked panels, σ(qiso), σ(qap), σ(fσ_r)/fσ_r, σ(m), with
Kaiser and REPT markers against DESI and the ours/DESI ratio annotated. The
Kaiser–REPT separation is the visual headline: Kaiser sits roughly half of DESI
on every panel and every tracer, REPT sits on top of it for LRG1 and within
10–20% for LRG2/QSO.

**`rho`** — the six correlations, which had no external check before this. Two
Kaiser failures are now visible as systematic, not incidental:

- ρ(qiso,qap): Kaiser is **negative for every tracer**, DESI positive for four
  of six. A sign error across the board, not a per-tracer fluctuation.
- ρ(f_sigmar,m): Kaiser sits at −0.25…−0.35 throughout, DESI at +0.2…+0.37.
  Same story.

REPT fixes both in sign. Residual REPT issues, also systematic:

- ρ(f_sigmar,m) is right in sign but **too weak** — near 0 against DESI's +0.24
- ρ(qiso,qap) and ρ(qiso,f_sigmar) go wrong for **ELG2 and QSO specifically**
  (ρ(qiso,qap) dips negative where DESI is positive; ρ(qiso,f_sigmar) reaches
  +0.41 against DESI's +0.08/+0.15)

ρ(qap,f_sigmar), the dominant AP–RSD degeneracy, is the best-behaved panel:
both theories track DESI's −0.53…−0.63, REPT slightly over-strong.

That ELG2 and QSO are the offenders in ρ matches §16's finding that σ agreement
degrades with redshift. Two independent symptoms pointing at the same place is
worth more than either alone, and makes the high-z tracers the next thing to
chase.

**`mean`** — carries a caveat that is the point of the panel rather than a
footnote. At the DESI fiducial cosmology our mean pipeline returns qiso = 1,
qap = 1 and dm = 0 **by construction**, so three of the four panels test whether
DESI's *data* is consistent with the fiducial, not whether our pipeline is
right. Only f_sigmar is predictive: f(z)·σ_r is an absolute number we compute
from the input cosmology. Both z_eff are annotated there, since fσ8 evolves fast
and ours are Fisher-weighted against DESI's volume-weighted. m is plotted as a
deviation on both sides — DESI's is already one, ours is absolute, and plotting
them raw would show a spurious ~0.58 offset (§17).

---

## §19 — The DESI survey window, done consistently, is a no-op for ShapeFit

§16/§18 left "we never apply DESI's survey window" as the leading suspect for
the residual σ gap. Tested on LRG2, the only tracer whose full-shape bundle we
have locally (`likelihood_spectrum-poles-rotated_syst-hod_LRG_GCcomb_z0.6-0.8_thetacut0.05.h5`).
**It is not the explanation.**

### Getting the window into desilike at all

Two separate obstacles, both now cleared:

1. Passing the bundle *path* makes lsstypes return the whole
   `GaussianLikelihood`, and desilike falls through to its deprecated pypower
   branch → `AttributeError: 'GaussianLikelihood' object has no attribute
   'deepcopy'`. Pass `bundle.window`, not the path.
2. `bundle.window` still fails, at `window.py:340`, `wmatrix.theory.ells`. This
   was previously written up here as a desilike-4cfd6bec-vs-lsstypes-1.1.0 API
   mismatch. **That was wrong.** The DR1 bundles ship the *rotated* window,
   whose theory axis is an `ObservableTree` — the P0/P2/P4 spectrum block
   (3×349) plus two `rotation` and one `photo` nuisance-template columns — and
   a tree legitimately has no `.ells`. Select the spectrum block on both axes:

   ```python
   W = (bundle.window.at.theory.get(observables='spectrum')
                     .at.observable.get(observables='spectrum'))   # (72, 1047)
   ```

   No desilike fork, no version bump. This does drop the 3 systematic-template
   columns DESI marginalizes over, which makes the result mildly optimistic.

### The covariance does not follow the window

`ObservablesCovarianceMatrix` has **no window handling at all** — grep
`wmatrix|window` in `observables/galaxy_clustering/covariance.py` returns
nothing. So `wmatrix=W` convolves the theory and its derivatives and leaves the
covariance unconvolved. Measured on LRG2:

| | diag ours/DESI | P0 nearest-neighbour corr |
|---|---|---|
| no window | 1.586 | 0.059 |
| `wmatrix=W`, desilike's covariance | 1.594 | 0.063 |
| `C_obs = M C_kin M^T` | **0.815** | **0.788** |
| DESI (EZmock, rotated) | 1 | 0.666 |

That middle row is a trap: smoothed derivatives against an unsmoothed
covariance double-counts the window's information loss and inflates σ by
1.38×/1.30× on qiso/qap. Any number produced that way is meaningless.

The two outer rows are the real finding. Our analytic Gaussian covariance was
never 1.6× too large — that ratio was comparing an unconvolved covariance to a
convolved one. Rotated properly it lands at **0.815** of DESI's, with the right
correlation structure, which is exactly the modest non-Gaussian deficit the BAO
side already documents (config/bundle 0.66–0.88, `bao` CHANGELOG). `compare_to_desi.py --check cov` compares the *unrotated* covariances and so
still reports ~1.6; its docstring now carries the corrected reading.

`C_kin` is built by calling `build_shapefit_likelihood` again on the window's
own theory grid — `ells=(0,2,4)`, `klim_spec=(0.0005, 0.3495, 0.001)`,
`skip_kmin_guard=True` (new kwarg; the guard would clamp kmin to 0.0052 and
break the grid match). 1047×1047, 36 s. The k grids agree to 2.8e-16.

### Result: the window barely moves the compressed parameters

LRG2, REPT, ours/DESI:

| | no window | W, derivs only | **W, consistent** | DESI |
|---|---|---|---|---|
| σ(qiso) | 0.82 | 1.12 | **0.81** | — |
| σ(qap) | 0.85 | 1.10 | **0.79** | — |
| σ(fσ_r)/fσ_r | 0.91 | 1.00 | **0.85** | — |
| σ(m) | 0.87 | 0.89 | **0.80** | — |

Every ρ moves by less than 0.03 between the unwindowed and consistently-windowed
runs. Derivative smoothing and covariance correlation cancel almost exactly, and
what survives makes the fit *slightly tighter*, not looser.

### Consequences

- **Production stays windowless.** It costs 36 s/cosmology (≈15× the current
  per-sample cost) to change σ by ~5% in the wrong direction. The hook and
  `skip_kmin_guard` stay for diagnostics.
- **The high-z degradation is not geometry.** ELG2/QSO at 0.54–0.65 (§16) has
  to be physics or nuisance freedom. The remaining full-shape bundles drop off
  the critical path — worth having, no longer blocking.
- **The residual ~20% is accounted for.** Our covariance sits at 0.815 of
  DESI's, worth ~0.90 on σ on its own; the rest is Fisher-vs-MCMC, the effect
  already established on the BAO side. Neither is a knob to tune — the first is
  the known non-Gaussian deficit, the second is expected from a Gaussianised
  posterior.

  **It is NOT a thin nuisance set** — an earlier draft of this section said we
  marginalize b1p/sn0/σ_par against DESI's full EFT basis. Wrong, and worth
  recording so it does not get re-derived. Dumping `likelihood.varied_params`
  on the REPT path gives 11: qiso, qap, dm, df plus **b1p U[0,3], b2p N(0,5),
  bsp N(0,5), alpha0p N(0,12.5), alpha2p N(0,12.5), sn0p N(0,2), sn2p
  N(0,5)** — `prior_basis='physical'` ships the whole set with the KP5 prior
  widths, and all 7 are Schur-marginalized. The `{b1, sn0, σ_par}` set is the
  *Kaiser* path, retired in §15. `float_sigma_damp` is a no-op under REPT,
  since `theory_fiducial_params` hands it only `b1p`.

  **And there are no model differences left either** — checked line by line
  against arXiv:2411.12021 §4.7 and Table 4:

  | DESI baseline | ours |
  |---|---|
  | ℓ = 0, 2 — hexadecapole explicitly dropped (§4.7 item 3: "it causes stronger prior weight effects") | ℓ = (0, 2) ✓ |
  | 0.02 < k < 0.20, Δk = 0.005 | `_KLIM = (0.02, 0.2, 0.005)` ✓ |
  | velocileptors **EPT** (§4.7 item 2; Fig. 10 legend "velocileptors EPT (baseline)") | `REPTVelocileptors...` ✓ |
  | b3 **fixed null** ("quite degenerate with the counterterms") | not varied ✓ |
  | α4, SN4 — absent, follow ℓ=4 | absent ✓ |
  | α_iso, α_AP U[0.8,1.2]; f/f_fid U[0,2] | qiso, qap, df ✓ |
  | (1+b1)σ8 U[0,3]; b2σ8², bsσ8² N[0,5²] | b1p, b2p, bsp ✓ |
  | α0, α2 N[0,12.5²] | alpha0p, alpha2p ✓ |
  | SN0 N[0,2²]×1/n̄; SN2 N[0,5²]×f_sat σ_v²/n̄ | sn0p, sn2p ✓ (that normalisation *is* `prior_basis='physical'`) |
  | m U[−0.8, 0.8] | dm U[−3, 3] — **the only difference, and inert** |

  The `dm` width does not matter: a uniform prior contributes nothing to a
  Fisher matrix, and DESI's own σ(m) ≈ 0.069 is nowhere near ±0.8, so it is not
  truncating their posterior either. Table 4's caption calling the biases
  "Lagrangian basis" is the parameterisation, not the code — the baseline is
  Eulerian EPT.

  So the modelling side is settled and should not be reopened as an explanation
  for the residual.

---

## §20 — DESI's fiducial cosmology, and two transcription errors it exposed

"Which cosmology are the published ShapeFit numbers tied to?" — §4.7 item 10
and Table 6, row 1: **AbacusSummit c000, "Planck ΛCDM"**.

| ω_b | ω_cdm | h | 10⁹A_s | n_s | N_ur | w₀ | w_a |
|---|---|---|---|---|---|---|---|
| 0.02237 | 0.1200 | 0.6736 | 2.0830 | 0.9649 | 2.0328 | −1 | 0 |

N_ur = 2.0328 is one massive neutrino at 0.06 eV. One cosmology does both jobs:
the **grid** cosmology that turns redshifts into comoving distances, and the
ShapeFit **template** cosmology generating the reference P_lin(k) — *"For
simplicity, this cosmology, namely template cosmology, is chosen to be the same
as the grid cosmology."* This is exactly cosmoprimo's `("DESI", {})`, which the
pipeline already uses.

### Table 11 validates our fiducial distances

Appendix C publishes the fiducial D_M/r_d, D_H/r_d, D_V/r_d, D_H/D_M, σ_s8 and
fσ_s8 per bin. `fiducial_dv_dhdm` reproduces them to **≤0.13%** on all six
tracers, and our r_d = 99.0844 Mpc against their 99.0792 (0.005%). Independent
confirmation that our fiducial cosmology *and* our D_H/D_M/D_V conventions are
DESI's. (Their caption labels r_d "Mpc/h"; that is a slip — in Mpc/h it is
66.74.)

Table 11 is now transcribed into `desi_reference._T11` and
`sigma_targets` divides by **those** published values rather than recomputing
them. There is no reason to recompute a number DESI printed.
`fiducial_dv_dhdm` stays as the cross-check.

### Two errors of ours that this caught

1. **Rounded z_eff.** The Appendix A headings round to 2 d.p. ("at z_eff =
   0.30"); Table 1 has 0.295, 0.510, 0.706, 0.919, 1.317, 1.491. We transcribed
   the headings, and those z were feeding the fiducial denominators in
   `sigma_targets`. Corrected shifts in DESI's σ:

   | | σ(qiso) | σ(qap) |
   |---|---|---|
   | BGS | +1.39% | −1.69% |
   | LRG2 | +0.43% | −0.74% |
   | ELG2 | +0.11% | −0.31% |
   | LRG1 / LRG3 / QSO | ≤0.09% | ≤0.19% |

   BGS was the worst by an order of magnitude — a ~1.5% error on the tracer
   whose scorecard entry (0.62/0.94/0.67/0.68) is already the odd one out.
   Also fixed `_DESI_ZEFF` in `compare_to_desi.py`, which carried the **BAO**
   paper's 0.930 and 1.484 for LRG3 and QSO instead of full-shape's 0.919 and
   1.491.

2. **Wrong fiducial A_s.** Every fiducial sample in `shapefit/` used
   `ln10A_s = 3.044`, the Planck 2018 TT,TE,EE+lowE+lensing value. DESI's
   fiducial is A_s = 2.083e-9, i.e. **ln10A_s = 3.036394**. We were 0.76% high
   in A_s, 0.38% in σ8, and therefore 0.38% high in every mean-pipeline
   f_sigmar. Negligible for the σ targets (a fiducial shift, not a derivative
   one) but wrong, and free to correct. Changed in `compare_to_desi.py`,
   `validate_forecast.py`, `validate_mean.py`, `generate_mean_data.py` and the
   `regress_sigmas.py` probe grid.

The regress grid change means the golden baseline must be regenerated — it was
already stale from the §14 damping fix, the §15 theory dispatch and the §18
area fix, so this costs nothing extra. **Any σ ratio quoted before this entry
carries the z-rounding error**, largest for BGS.

---

## §21 — Golden regression baseline regenerated

`golden_4cfd6bec.npz` had been stale since §14 and was invalidated again by
§20's probe-grid change. Regenerated, 1158 arrays, ~11 min.

**Reproducibility verified.** Two independent dumps from the same tree compare
**bit-identical on all 1158 arrays** — which is the harness's entire purpose,
since these are emulator training labels and it exact-compares.

Old vs new differs on **1050 / 1158** arrays. Largest relative deltas are QSO
`C_gauss`/`C_total` at ~1.95, consistent with §18's footprint fix (14000 →
7500 h⁻²Mpc² is 1.867 in a covariance). At the fiducial cosmology, the ten
emulator targets moved:

| new/old | σ(qiso) | σ(qap) | σ(fσ_r) | σ(m) |
|---|---|---|---|---|
| BGS | 0.945 | 0.907 | 0.987 | 0.988 |
| LRG1 | 1.005 | 0.963 | 1.012 | 1.014 |
| LRG2 | 1.023 | 0.984 | 1.022 | 1.027 |
| LRG3_ELG1 | 0.960 | 0.932 | 1.009 | 0.998 |
| ELG2 | 0.891 | 0.848 | 0.903 | 0.984 |
| QSO | 0.852 | 0.829 | 0.834 | 0.863 |

ρ shifts are larger than the σ ones and systematic in sign across all six
tracers: ρ(f_sigmar,m) −0.15…−0.25, ρ(qiso,m) −0.01…−0.19, ρ(qiso,qap)
−0.09…−0.14, ρ(qiso,f_sigmar) +0.00…+0.06.

These are the *cumulative* effect of §14 (damping), §18 (area) and §20 (A_s),
and this comparison does not separate them — the old dump predates all three
and no intermediate baselines were kept. It is recorded as a magnitude check,
not an attribution.

`z_eff` also moved, which is correct and not a bug: the FKP band weight runs
through P_g(k), so a change in A_s shifts the weighting and hence the
Fisher-weighted z_eff.

### Two caveats on this baseline

1. **It is a Kaiser baseline.** `build_shapefit_likelihood` still defaults to
   `KaiserTracerPowerSpectrumMultipoles` (core.py:391) and the harness does not
   override it, so none of §15/§16's REPT work is exercised here. Promoting
   REPT to the production default invalidates this file and requires another
   regeneration.
2. It is not evidence that any of §14/§18/§20 is *right* — only that the
   pipeline is now self-consistent and reproducible. Correctness against DESI
   is §16/§19/§20's business.

---

## §22 — REPT promoted to the production theory

The open question was never whether REPT models better — §15/§16 settled that,
and §20 confirmed it *is* DESI's baseline. It was robustness: Kaiser is
analytic and cannot fail, REPT is a loop integrator, and the `base` box runs to
ω_cdm ∈ [0.01, 0.99], h ∈ [0.2, 1.0]. The ≥95% acceptance target had only ever
been measured against Kaiser.

Audit: 64 Latin-hypercube draws over the real `base` box, LRG2, both theories,
same draw, single process.

**REPT and Kaiser fail on exactly the same samples.** Identical failure lists,
and every failure is `unphysical Omega_m outside [0.01, 0.99]` — the prior box
rejecting itself before any theory is evaluated. REPT adds **zero** failures.
That is the whole robustness question, answered.

Two things the audit turned up that are worth recording:

- **Acceptance is 42.2%, and that is the prior box, not the theory.** Ω_m =
  (ω_cdm + ω_b)/h² exceeds 0.99 over most of the box. Consistent with the known
  "Ω_m box keeps ~38% and skews high". Costs attempts, not samples: the
  generator loops until `n_samples` accepted rows exist.
- **Cost is ~3.2×, not the 1.57× carried since §15.** 27 accepted samples took
  1.5 min under Kaiser and 4.8 min under REPT (≈3.3 s vs ≈10.7 s each). The
  audit script's "1.02× median" line is meaningless and should be ignored —
  more than half the draws fail instantly, so the median is 0.00 s for both.
  Total time is the honest metric here.

Over the 27 shared samples REPT/Kaiser σ ratios are 1.56 (qiso), 1.29 (qap),
1.48 (fσ_r), 1.61 (m) — Kaiser under-reports across the box, not just at the
fiducial.

### What changed

`build_shapefit_likelihood(theory_cls=...)` now defaults to
`REPTVelocileptorsTracerPowerSpectrumMultipoles`. There is no `--theory` flag
anywhere, by design: the generators, the regression harness and the validators
all read this one default, so the switch is a single line and cannot drift
between them.

New `default_theory_kwargs(theory_cls, tracer_bin)` supplies
`prior_basis='physical'` plus the per-tracer preset, resolved from
`tracers.yaml` rather than passed in. The preset picks (fsat, sigv), which set
the SN2 prior width — DESI's f_sat σ_v²/n̄ normalisation. desilike accepts only
BGS/LRG/ELG/QSO, so our MIX bin maps to **LRG**, since DESI's own 0.8–1.1
full-shape bin is LRG-only and that is the sample the prior was tuned against.
Unknown tracer types raise rather than defaulting; a silently wrong preset
would be an invisibly wrong prior.

Verified end-to-end: `run_fisher` on LRG2 with no theory arguments returns
0.81 / 0.85 / 0.91 / 0.87 of DESI, matching the §19 REPT scorecard.

**§21's golden baseline is now invalid** — it was dumped under the Kaiser
default. Regenerate.

---

## §23 — First REPT training set, and the mean pipeline validated against Table 11

Generated `dr1/base/{covar,mean}/v1`, all six tracers, 512 accepted samples
each (409 train / 103 test), on the §22 REPT default.

**Correction to an earlier claim in this session.** It was stated that nothing
had been generated since the July rebuild. Wrong — a `find -maxdepth 4` missed
the tree, which sits at depth 6 under `bedcosmo/num_tracers/emulator/shapefit/`.
What was already there:

| path | n | date | what |
|---|---|---|---|
| `base/covar/v3` | 20000 | 2026-03-19 | legacy toy pipeline, pre-dataset-segment layout, has `Lya_QSO` |
| `dr1/base/{covar,mean}/v99` | 204 / 409 | 2026-07-27 | rebuilt pipeline, smoke test |
| `dr1/base/{covar,mean}/v100` | 800 / 1600 | 2026-07-29 | rebuilt pipeline, smoke test |

All superseded regardless (v3 predates even the de-wiggling fix), but the claim
was wrong as stated. The auto-versioner consequently landed production at
v101, next to those two smoke tests; it was renamed to **v1** afterwards.
Nothing inside the .npz records a version, and no model had been trained
against it, so the rename is a plain directory move with no stale references.
The v99/v100 smoke tests are left in place — superseded, not deleted.

### Validation

*covar*: all six clean — finite throughout, every ρ strictly inside (−1, 1),
every σ positive, target/param ordering identical across all 12 files. Median
σ(qiso) orders by effective volume (LRG3_ELG1 0.040 tightest → BGS 0.089).

Confirmed the REPT switch reached the **data**, not just a one-off call, by
comparing LRG2 v100 (Kaiser) against v101 (REPT) medians: σ(qiso) ×1.50,
σ(fσ_r) ×1.63, σ(m) ×1.90, and ρ(f_sigmar,m) −0.21 → −0.55, the §15 sign-
strength change. σ(qap) went ×0.90 against the audit's ×1.29 — different seeds,
409 vs 800 samples, medians over a box dominated by extreme cosmologies. Worth
a matched-cosmology look, not a red flag.

*mean*: **f_sigmar reproduces DESI's Table 11 fiducial.** This is the only
predictive panel — qiso and qap are 1 by construction at the fiducial — and it
lands:

| | ours | DESI T11 | ratio |
|---|---|---|---|
| BGS | 0.47206 | 0.4723 | 0.9995 |
| LRG1 | 0.47331 | 0.4733 | 1.0000 |
| LRG2 | 0.46084 | 0.4608 | 1.0001 |
| LRG3_ELG1 | 0.43684 | 0.4398 | 0.9933 |
| ELG2 | 0.39600 | 0.3944 | 1.0041 |
| QSO | 0.39146 | 0.3750 | 1.0439 |

Four tracers to ≤0.4%. The two that miss are the two with known offsets:
LRG3_ELG1 is a different galaxy sample (LRG+ELG1 vs DESI's LRG-only) at
z_eff 0.945 vs 0.919, and QSO's z_eff is 1.343 vs DESI's 1.491 by design
(ours Fisher-weighted, theirs volume-weighted). fσ8 falls with z, so a lower
z_eff must give a higher fσ8 — both deviate in the right direction and by
about the right size.

### The m convention, settled for bedcosmo

At the fiducial input cosmology our mean pipeline returns **m = −0.5776**
(LRG2), i.e. the **absolute** slope. DESI's Eq. (4.9) m is a **deviation** —
their measured LRG2 value is +0.0467, ~0 at the fiducial. The conversion is
`dm = m − m_fid`, and m_fid is near-constant across tracers because m is a
*shape* parameter and linear shape does not evolve with z:

    BGS −0.577872  LRG1 −0.577702  LRG2 −0.577576
    LRG3_ELG1 −0.577402  ELG2 −0.577211  QSO −0.577194

That near-constancy also explains the flat median m (≈ −0.125) across tracers
in the generated data — expected, not a bug.

### Bug fixed: DR2 area in the mean eval path

`util.py:411` passed a hardcoded `14000.0` to `_fiducial_z_eff` while
`generate_mean_data.py` resolves `dataset_area(dataset)` = 7500 for DR1 — the
same footprint bug §18 fixed in `core.py`, surviving at another call site. Had
it mattered, eval would have scored the emulator against a z_eff it was never
trained on.

**It does not matter numerically: the area cancels exactly.** z_eff is a
volume-weighted average over redshift slices and the area multiplies every
slice identically, so it drops out of the normalised weight — all six tracers
agree to 5 decimal places between 7500 and 14000. Fixed anyway, since the
constant was wrong and inconsistent with the generator.

---

## §24 — REPT's k-range shifts the template's `m_fid` by 0.092 (no target affected)

Regenerating the golden baseline under REPT (§22) changed 816/1158 arrays.
Structurally correct: all 198 `mean/` arrays are **bit-identical** — the mean
pipeline uses `ShapeFitPowerSpectrumExtractor`, not `theory_cls`, so a theory
switch must not touch it — as are `obs_k`, `obs_ells` and `z_eff`. Everything
downstream of the theory moved.

One entry in that list needed explaining: `m_fid` shifted by **−0.0921,
identically on all six tracers** (−0.5775 → −0.6699), and `f_sigmar_fid` by a
uniform +0.031%.

### Cause, confirmed

`power_template.py:_set_base` computes

```python
state['m'] = np.diff(np.log(pknow_dd / pk_prim))[0] / np.diff(np.log(k))[0]
```

at `k = kp/s * [1∓0.01]`, kp = 0.03 — the log-slope of the **no-wiggle**
spectrum. `pknow_dd_interpolator` is built over whatever k grid the attached
theory requests, and `with_now='wallish2018'` fits its smooth component across
that range, so the range changes the no-wiggle spectrum and hence the slope.

A/B, LRG2 z_eff, same fiducial:

| | m_fid | template k grid |
|---|---|---|
| template standalone | −0.577531 | — |
| template + Kaiser | −0.577531 | 1.00e−3 … 1.00e0 (n=500) |
| template + REPT | **−0.669599** | **2.50e−4** … 1.01e0 (n=500) |
| `ShapeFitPowerSpectrumExtractor` | −0.577530 | — (mean pipeline) |

REPT asks for k down to 2.5e−4 rather than 1e−3 — 4× wider at the bottom, same
500 points. Three of the four agree to 1e−6; REPT is the outlier. This is the
same family as the known wallish2018 k-sensitivity, an order of magnitude
larger than the ~0.15% sawtooth already on record.

### Impact: none on any emulator target

An earlier note in this session called it a 1.3σ systematic for bedcosmo. **That
was wrong.**

- σ(m) is offset-invariant — `J = diag(1, 1, f_sigmar_fid, 1)`, the m entry is
  1, so σ(m) = σ(dm) wherever m_fid sits. Covar targets untouched.
- Absolute `m` is produced by the **mean** emulator, which uses the extractor
  and is theory-independent (hence the bit-identical `mean/` arrays).
- bedcosmo takes `m` from mean and σ(m) from covar, and never adds the two
  zero-points.

What is true is narrower: `dm` is defined relative to the attached template, so
`m = m_fid + dm` is internally self-consistent *within* the covar pipeline —
but the covar path's recorded `m_fid` now sits on a different zero-point from
the mean path's.

**Rule: do not use the covar path's `m_fid` as the absolute zero-point.** It is
theory-dependent bookkeeping. The extractor's −0.5775 (per-tracer values in
§23) is the reference, and it is the one the mean emulator is trained on.

`f_sigmar_fid` moves by the same mechanism, but there the attached template's
value is the *correct* one — `df` is defined relative to it, so using it is
required for self-consistency — and at +0.031% it is negligible either way.

---

## §25 — The other three mean targets, validated

§23 validated `f_sigmar` against DESI's Table 11 fiducial. The other three need
a different approach, because **at the fiducial cosmology qiso and qap are
exactly 1 and m is exactly m_fid, by construction** — the template's fiducial
*is* the input cosmology, so those panels test nothing there. They are only
testable off-fiducial.

### qiso, qap — against independently computed distances

Ours vs `D_V/r_d` and `D_H/D_M` built straight from cosmoprimo, both ratioed to
the fiducial, LRG2 z_eff:

| case | qiso ours/indep | qap ours/indep |
|---|---|---|
| fiducial | 1.00000 | 1.00000 |
| ω_cdm 0.09 | 0.99993 | 0.99995 |
| ω_cdm 0.16 | 1.00007 | 1.00004 |
| h 0.75 | 0.99994 | 0.99996 |
| h 0.60 | 1.00007 | 1.00004 |

**7e−5 across ±30% cosmology swings.** The AP mapping is right.

### m — against a reimplementation of the slope formula

Agreement to **6e−5** in dm and 5e−5 in the absolute value (−0.57758 vs
−0.57753), for ω_cdm, n_s and h perturbations.

Getting a *fair* reference took three attempts, and the two failures are worth
recording because both are easy to repeat:

1. **Dividing out the primordial spectrum.** `_set_base` does
   `if self.n_varied: pk_prim = ... else: pk_prim = np.ones_like(k)`. Our `dn`
   is fixed, so `n_varied=False` and m is the slope of the no-wiggle P
   **itself**, not of P/P_prim. The n_s rows exposed this exactly: ours tracks
   Δn_s (−0.04452 for n_s 0.9649→0.92, i.e. Δn_s = −0.0449) while the bad
   reference returned 0.000.
2. **Using the full linear spectrum.** kp = 0.03 sits below the first BAO peak
   at phase k·r_d ≈ 3, and perturbing ω_cdm moves r_d and hence the wiggle
   contribution to the slope. That left a spurious 0.08–0.11 gap on the Ω_m
   rows only — large enough to look like a real pipeline error. Applying
   `PowerSpectrumBAOFilter(engine='wallish2018')` to the reference collapsed it
   to 6e−5.

**Caveat on what this proves.** The reference shares the underlying wallish2018
engine — it is an independent *code path* (cosmoprimo's filter on a 1-d P(k,z)
vs desilike's template internals), so it validates the formula and the plumbing
but **cannot catch a flaw in the de-wiggling algorithm itself**. The known
~0.15% Ω_m-locked sawtooth would pass this test unnoticed.

### Status of the mean pipeline

| target | reference | agreement |
|---|---|---|
| qiso, qap | cosmoprimo distances, independent | 7e−5 |
| f_sigmar | DESI Table 11 fiducial (§23) | ≤0.4%, 4 tracers |
| m | wallish2018 slope, independent code path | 6e−5 |

### §25a — How much of the above is a real test (asked, and worth answering)

Grading the three checks by how much they could actually have failed:

**`f_sigmar` vs Table 11 — a real external test.** DESI computed 0.4608 for
LRG2 with their own pipeline and published it; nothing of ours entered that
number. It exercises the cosmology mapping, z_eff, f(z) and — the part most
likely to be silently wrong — the σ_s8 convention (cold+baryon vs total, r = 8
Mpc/h, no-wiggle vs full). A convention mismatch would show at 0.1–0.5%; we see
0.01%.

**`qiso`/`qap` — a wiring test, not a validation of the AP mapping.** It was
described that way above and that was too strong. The reference uses the same
cosmoprimo object *and* the D_V = D_H^⅓ D_M^⅔ z^⅓ formula copied from
`BAOExtractor._set_base` — the code under test. It catches inversions, wrong z,
wrong parameter mapping and unit slips, which is not nothing (exactly those
bugs — inverted qap, a spurious ×h — were caught this way earlier), but it
cannot catch a shared convention error. The external anchor for the distance
side is §20's `fiducial_dv_dhdm` vs Table 11 at ≤0.13%, not this.

**`m` vs the reimplemented slope — near-tautological.** Same engine, and the
formula was reimplemented from the source lines being checked. 6e−5 largely
means "the source was read correctly".

#### One genuinely non-circular test of m

With `n_varied=False`, m is the log-slope of P_nw ∝ k^{n_s} T²(k). Changing n_s
leaves T(k) untouched, so **dm must equal Δn_s exactly** — from the definition
of the primordial spectrum, not from any code.

| n_s | Δn_s | dm ours | dm/Δn_s |
|---|---|---|---|
| 0.8800 | −0.08490 | −0.08419 | 0.99160 |
| 0.9200 | −0.04490 | −0.04452 | 0.99160 |
| 1.0100 | +0.04510 | +0.04472 | 0.99160 |
| 1.0500 | +0.08510 | +0.08439 | 0.99160 |

Fit: `dm = 0.99160 Δn_s + 3.5e−10`. Perfectly linear, 0.84% shy of unity.

The **constancy** is the informative part: a purely multiplicative 0.84% with no
nonlinearity is the de-wiggling filter partially absorbing the primordial tilt
when it re-fits the smooth component — not noise, not plumbing. DESI's fiducial
de-wiggling is also Wallisch2018, so the bias is shared and largely cancels
against them.

This would catch a tilt applied twice, a wrong pivot, a parameter-mapping swap
or a sign error — none of which the reimplementation check could.

#### The gap that remains

n_s does not move T(k), so this says nothing about **m's Ω_m response** — and
Ω_m is the direction the emulator is mostly used in. There is currently no
non-circular check on it: any reference must reproduce the de-wiggling, which
is the k-range-sensitive component (§24) and the source of the known ~0.15%
Ω_m-locked sawtooth. Recorded as open, not solved.

---

## §26 — The 0.815 covariance ratio is mostly the shot-noise floor, not non-Gaussianity

Prompted by asking which of this session's checks are circular. The LRG2 checks
are the least circular work here — they compare against DESI **data products**
(EZmock covariance, measured spectra, randoms-derived window, measured shot
noise, published MCMC constraints), not against reimplementations of our own
code. Running the most model-independent of them turned up a problem.

### `--check shot` fails at 30%

| | n_eff | P_shot |
|---|---|---|
| ours (FKP V_eff → n_eff) | 2.7342e−04 | 3657.3 |
| DESI measured (`num_shotnoise/norm`) | 1.9122e−04 | 5229.5 |
| ratio | 1.430 | **0.699** |

### It explains the covariance deficit

If the shot-noise floor were the only error, the Gaussian covariance ratio would
be ((P0 + P_shot_ours)/(P0 + P_shot_DESI))². On our band:

| k | P0 | predicted cov ratio |
|---|---|---|
| 0.022 | 67094 | 0.957 |
| 0.063 | 30562 | 0.914 |
| 0.108 | 15521 | 0.854 |
| 0.153 | 10593 | 0.811 |
| 0.198 | 7925 | 0.775 |

**Band-median 0.852, against the measured 0.815.** So the shot-noise floor
accounts for most of the 18.5% deficit, leaving ~4% for genuine non-Gaussian
effects.

**This corrects §19**, which called 0.815 "the same modest non-Gaussian deficit
the BAO side documents (config/bundle 0.66–0.88)". That attribution is not
supported. The k-dependence is the giveaway: the predicted ratio steepens from
0.957 to 0.775 exactly as P0 falls toward the shot-noise floor, and a
non-Gaussian deficit has no reason to take that shape. (Caveat: the prediction
uses windowless P0 while 0.815 is the rotated comparison — fine for the
argument, not for a precise budget.)

### What is NOT established

That our n_eff is *wrong*. The two numbers are different definitions: ours is
the single effective density reproducing the FKP V_eff, DESI's is I₁₂/I₂₂, the
estimator's actual shot noise. With a varying n(z) these need not agree, which
is why an earlier lead here was retracted on the grounds that
`bao/config_space.py` carries the identical offset. But that establishes
common-mode, not correctness — and the quantitative link to the covariance is a
much sharper handle than existed then.

This also plausibly feeds the σ scorecard: a covariance low by ~0.85 is ~0.92
in σ, and we sit at 0.81–0.85 against DESI. Between this and Fisher-vs-MCMC the
residual is accounted for without invoking a non-Gaussian deficit at all.

**Open, and now the top item**: decide whether the V_eff-matched n_eff is the
right quantity to set the covariance shot-noise floor, or whether the floor
should be set from I₁₂/I₂₂ directly. It affects every σ in both pipelines.

### §26a — It is not the V_eff-vs-I₁₂/I₂₂ definition (hypothesis killed)

§26 proposed that the shot-noise gap came from using the V_eff-matched n_eff
where the covariance wants the estimator's own I₁₂/I₂₂, and flagged switching
them as the top open item. **Tested and false.** Computed first-principles from
our own n(z) slices (no DESI data — n̄ = N·frac/V_bin, w = 1/(1+n̄P_FKP)):

| | P_shot |
|---|---|
| ours, V_eff-matched n_eff | 3657.3 |
| ours, I₁₂/I₂₂ first-principles | **3597.7** |
| DESI measured | 5229.5 |

The two of ours agree to 2%; the choice between them is irrelevant. Insensitive
to P_FKP too (3597.7 / 3597.5 / 3590.6 at P_FKP = 1e4 / 8.9e3 / 0), because our
constructed n̄ is nearly flat across the bin (2.66–3.01e−4), so the w² weighting
has almost nothing to bite on.

**Do not spend effort switching the covariance floor to I₁₂/I₂₂.** §26's
numerical finding stands — the shot-noise offset does explain most of the 0.815
covariance ratio, so §19's non-Gaussian attribution is still wrong — but the
*cause* is a ~1.45× error in the effective density itself, not the definition.

#### Two things that turned up

**`nbar_file` is on a different area normalisation.** `nbar_ours/nbar_file` is
**0.524 in every slice** — a pure constant — and integrating `nbar_file` gives
N = 1,473,377 against Table 1's 771,875 (ratio 0.5239). This is the "computed
at the file's effective area" caveat in `_load_nz_slice_fractions`'s docstring.
Harmless as used, since the pipeline rebuilds n̄ = N·frac/V and never reads
`nbar_file` for density — but it must not be used directly, and anything that
does is wrong by 1.9×.

**Leading candidate for the residual 1.45×: weights.** DESI's `num_shotnoise`
is Σw²_tot over the real catalogue — completeness and redshift-failure weights
included, plus the α²·randoms term. Our calculation assumes ideal Poisson
sampling with no completeness weighting whatsoever. 5229.5/3597.7 = **1.454**,
the right ballpark for ⟨w²⟩/⟨w⟩² with DESI LRG completeness weights. Stated as
a plausible size, **not** a measurement — it has not been checked against the
actual weight distribution.

If it holds, the forecast is optimistic for a concrete physical reason:
weighted galaxies inflate shot noise without adding proportionate information.
Whether a survey-design forecast *should* carry that is a separate question —
it is a property of the observing strategy, and folding in a measured weight
variance would be exactly the kind of data-derived calibration this project
rejects. Computing it from an assumed completeness model would not be.

### §26b — The interface should carry N_eff, not N_success

bedcosmo already applies completeness upstream: its `N_tracers` is the number
of **successful observations**, not targets. That is the right convention, and
it matches — our `ntracers('LRG2','dr1')` = 771,894 against DESI Table 1's
N_tracer = 771,875. It also retires a concern raised earlier in this session
that a perfect-completeness forecast would bias the design optimum toward too
many tracers: it does not, because the fibres are charged for upstream.

**But the shot noise responds to a different count.** Completeness weights
restore the *target* density, so Σw ≈ N_target, while the estimator
normalisation goes as (Σw)² and the shot-noise term as Σw². Hence

    P_shot ∝ V·Σw² / (Σw)² = V / N_eff,     N_eff ≡ (Σw)² / Σw²

and by Cauchy–Schwarz **N_eff ≤ N_success**, with equality only if every weight
is identical. Neither targets nor successes: the shot noise sees the effective
number of *independent* observations, which depends on how completeness varies
across the footprint, not on its mean.

LRG2:

| | |
|---|---|
| N_success | 771,894 |
| V/N_success | 3595.5 |
| DESI measured P_shot | 5229.5 |
| implied N_eff | 530,705 |
| N_eff/N_success | 0.6875 |
| implied 1 + Var(w)/⟨w⟩² | 1.4545 |
| implied σ_w/⟨w⟩ | 0.674 |

Feeding N_eff reproduces DESI's measured shot noise exactly, and it is coherent
throughout: n_eff flows into the FKP weights and V_eff as well, and the
sample-variance term (P²/N_modes) has no n̄ dependence, so nothing
double-counts. **No pipeline change is required — this is a definitional change
to what the design variable means.**

Open question for bedcosmo: does its completeness model produce the weight
*distribution* (→ N_eff is computable) or only the mean (→ only N_success is)?
Pass-coverage inhomogeneity is what drives the dispersion.

**Caveat.** The whole 1.45× was *assumed* to be weight dispersion and then
solved for; σ_w/⟨w⟩ = 0.674 is what would be required, not what has been
observed. Part of the gap could be our shell volume, the n(z) shape, the
α·randoms term, or a convention in DESI's `norm`. Checking it means looking at
the actual DR1 LRG weight distribution — not done.

### §26c — bedcosmo's completeness model is mean-only, so N_eff is not available

Read `~/bedcosmo/src/bedcosmo/num_tracers/experiment.py` and
`data/desi/bao_dr1/desi_tracers.csv`. Completeness is two **per-tracer scalars**:

    N_tracers = targets x comp x efficiency

`comp` is mean fibre-assignment completeness (LRG 0.693, ELG 0.352, QSO 0.874,
BGS 0.636), `efficiency` the mean redshift success rate (LRG 0.991, ELG/QSO
0.727/0.668). The chain reproduces DESI Table 1's N_tracer essentially exactly:

| | bedcosmo | Table 1 |
|---|---|---|
| BGS | 300,017 | 300,017 |
| LRG1 | 506,911 | 506,905 |
| LRG2 | 771,894 | 771,875 |
| LRG3 | 859,822 | 859,824 |
| ELG2 | 1,415,707 | 1,415,687 |
| QSO | 856,652 | 856,652 |

**The interface convention is confirmed correct.** `N_tracers` is the
redshift-confirmed count and that is what this pipeline wants.

**But N_eff cannot come from this model**, and no refinement of a scalar would
help. Under uniform completeness C every weight is 1/C, so Σw = N_target,
Σw² = N_success/C², and

    N_eff = (Σw)²/Σw² = N_success   exactly.

Mean completeness cancels out of the shot-noise inflation entirely. Only the
**spatial dispersion** of completeness contributes, and nothing in the model
represents it. Carrying §26b's N_eff would require a pass-coverage /
fibre-assignment dispersion model that does not currently exist on either side.

**Numerology to check, not an explanation:** 1/comp(LRG) = 1.443 sits 0.8% from
the 1.4545 the shot noise requires. Suggestive, but working through the FKP
normalisation the mean completeness cancels (both S and A carry it), so there is
no derivation behind it. Recorded so it is not mistaken for a result.

### Interim position

The forecast assumes every redshift-confirmed object is an independent Poisson
sample. Real weighted galaxies are not, so our shot-noise floor is ~1.45× low on
LRG2, the Gaussian covariance ~0.85× low, and σ correspondingly tight — which
together with Fisher-vs-MCMC accounts for the 0.81–0.85 scorecard without
invoking a non-Gaussian deficit (§26, correcting §19).

This is a **stated limitation**, not something to patch with a constant: a
hardcoded 1.45 does not vary with the design variable, which is the one thing a
design forecast needs it to do.

## §27 — Verifying the shot-noise attribution (option 3)

Before building any dispersion model, check that dispersion is actually the
cause. Three results.

### 1. The 1/comp numerology is dead, analytically

§26c flagged that 1/comp(LRG) = 1.443 sits 0.8% from the required 1.4545.
Worked through: completeness weights restore the target density, so
Σ_gal w_comp·X → ∫ n̄_target X dV, giving

    P_shot = ∫ n̄_t w_comp w_F² dV / ∫ n̄_t² w_F² dV  →  1/(C n̄_target) = 1/n̄_obs

The mean completeness **cancels identically**. Under uniform completeness
P_shot = V/N_success exactly, whatever C is. Coincidence, confirmed by
derivation rather than by inspection. This also rules out any mean-completeness
scalar as the fix — consistent with §26c's Cauchy–Schwarz argument
(N_eff = N_success under uniform weights).

### 2. Our volume and n̄ are right — the cross-check is DESI's own V_eff

Table 1 publishes V_eff per tracer. Ours against theirs (converted to (Gpc/h)³
with h = 0.6736):

| tracer | ours | Table 1 | ratio |
|---|---|---|---|
| BGS | 0.523 | 0.520 | **1.007** |
| LRG1 | 0.918 | 0.795 | 1.155 |
| LRG2 | 1.407 | 1.223 | 1.151 |
| LRG3_ELG1 | 3.043 | 1.528 | 1.991 |
| ELG2 | 0.778 | 0.825 | **0.943** |
| QSO | 0.446 | 0.458 | **0.972** |

BGS, ELG2 and QSO land within 6%; LRG is 15% high; LRG3_ELG1's factor 2 is the
known sample mismatch (ours is LRG+ELG1, DESI's LRG-only). **Nothing is wrong
by 1.45×** — the volume/n̄ construction is sound, so the shot-noise gap is not a
volume error.

### 3. DESI's own two numbers are mutually inconsistent under a uniform n̄ — which is the evidence

For LRG2, solving for the n̄ scaling each DESI quantity implies:

| from | implied n̄ / ours |
|---|---|
| their V_eff | 0.80 |
| their P_shot | 0.6875 |

A **uniform** survey admits one n̄ satisfying both V_eff = V(n̄P/(1+n̄P))² and
P_shot = 1/n̄. These differ by 16%, and in the direction dispersion predicts:
V_eff is information-weighted and favours dense regions, P_shot is a w²-weighted
mean of 1/n̄ and favours sparse ones, so n̄(V_eff) > n̄(P_shot) necessarily.

That ordering is a **signature of spatial dispersion**, obtained from two
independent published DESI quantities with no per-galaxy weights required.

### Verdict, and what is still open

Dispersion is **supported, not proven**. Supported: the ordering above, and the
elimination of mean-completeness and volume as causes. Not proven: the size.
Something must also account for why V_eff and P_shot imply 0.80 and 0.6875
rather than a single number — and 15% of the LRG V_eff gap is unexplained on
its own.

The decisive test is the cross-tracer one: `comp` spans 0.352–0.874, so the
required inflation factor either tracks the completeness pattern or it does not.
**Blocked** — only the LRG2 full-shape bundle is local, the plain covariance
files store `num_shotnoise = 0, norm = 1` placeholders, and data.desi.lbl.gov is
still serving the NERSC-outage page (`server: GitHub.com` on every path). The
other five bundles are the unblocking item.

### §27a — Half the cross-tracer test needs no bundles: it is NOT completeness

§27 called the cross-tracer test blocked. Half of it is not: **Table 1 publishes
V_eff for all six tracers**, and only P_shot is bundle-gated. Solving for the n̄
scale `s` that reconciles our V_eff with theirs:

| tracer | s | comp |
|---|---|---|
| BGS | 0.987 | 0.636 |
| LRG1 | 0.792 | 0.693 |
| LRG2 | 0.798 | 0.693 |
| LRG3_ELG1 | 0.392 | 0.693 (sample mismatch — excluded) |
| ELG2 | **1.041** | **0.352** |
| QSO | 1.016 | 0.874 |

**`s` does not track completeness.** `comp` spans a factor 2.5; `s` spans
0.79–1.04. ELG2 decides it: worst completeness by far, yet needs no n̄
correction at all — the reverse of what a completeness-driven deficit requires.
(The correlation, −0.283 on five points, is consistent with zero and should not
be leaned on; the **range mismatch** is the argument.)

Third independent strike against completeness, after §26c's Cauchy–Schwarz
(N_eff = N_success under uniform weights) and §27's derivation (mean
completeness cancels from S and A alike).

#### What LRG2 + Table 1 establish, and what still needs the bundles

Established:
1. The survey window is a no-op for the compressed parameters (§19).
2. The analytic Gaussian covariance machinery is validated against 1000 EZmocks
   — 0.815 with the right correlation structure. Two methodologically disjoint
   calculations at 18%.
3. That 18% is the shot-noise floor, not non-Gaussianity (§26).
4. The n̄ deficit is **LRG-specific and ~20%** (all three LRG bins low; BGS,
   ELG2, QSO within 4%). A tracer-specific signal, not a global calibration.
5. It is not mean completeness — three ways.

Still open: for LRG2, V_eff implies s = 0.792 but P_shot implies 0.6875. Real
inconsistency, in the direction dispersion predicts. But **V_eff is the weak
probe** — it saturates where n̄P ≫ 1, so it is blind to the sparse tail that
sets shot noise. A null result there cannot refute dispersion, only fail to
confirm it.

The bundles now answer a sharper question than "is it completeness" (answered,
no): **why is LRG specifically ~20% off, and does the P_shot deficit track that
pattern or a different one?**

## §28 — n(z) slice audit: a harmless parser bug, and a RETRACTION of §27's dispersion evidence

### The slice files are sound where it matters

Audited all six. `slice_fraction` sums to **exactly 1.000000** for every tracer,
and slice coverage matches `tracers.yaml` zrange exactly (BGS 0.10–0.40,
LRG1 0.40–0.60, LRG2 0.60–0.80, LRG3_ELG1 0.80–1.10, ELG2 1.10–1.60,
QSO 0.80–2.10).

**One real bug, harmless.** LRG2 is the only tracer with a non-uniform
`file_area_deg2`: its first slice (0.60–0.62) carries 30092.2 against 20061.5
everywhere else — **exactly 1.5×**, i.e. the area accumulator summed 3 file-rows
instead of 2. That slice is the trimmed bin boundary (`Nbin_file` 241310.6 vs
`shape_weight` 162885.2, trim 0.674, which matches the comoving-volume fraction
of trimming a native ~0.59–0.62 bin to 0.60–0.62 — the trimming itself is
correct). It is confined to the `file_area_deg2` /
`file_effective_area_deg2` **metadata** columns.

Two claims made about this in passing were both wrong, and they cancelled:
`nbar_file` is **not** corrupted — it is `shape_weight / volume_file_trimmed`
exactly on every slice, built from counts and volumes and never from the area,
and the density sequence is smooth across the bad row (5.4535, 5.4011, 5.2802,
… 5.7359 e−4; a 1.5× error would be glaring). And the pipeline **does** read
`nbar_file` — `shapefit/core.py:386` and `bao/core.py:221` use it for the
per-slice FKP weight that sets `z_eff`, and `bao/fkp_analytic_cov.py:235` reads
it directly. So it is harmless for the opposite reason to the one first given:
the pipeline consumes `nbar_file`, and `nbar_file` is clean.

Not the cause of anything, and LRG1 shows the same anomaly-free but equally low
V_eff, so it could not have been.

### RETRACTION: the V_eff/P_shot "inconsistency" was a P₀ artifact

§27 argued that DESI's V_eff and P_shot imply different n̄ (0.80 vs 0.6875) in
the direction dispersion predicts, and called that the positive evidence for
weight dispersion. **That is wrong.**

V_eff constrains only the **product** n̄·P₀ — s is exactly ∝ 1/P₀ — while
P_shot = I₁₂/I₂₂ is P₀-independent. §27 used Table 1's "∼8.9×10³", but DESI's
standard LRG FKP weight is P₀ = 10⁴:

| assumed P₀ | s from V_eff | s from P_shot | ratio |
|---|---|---|---|
| 8900 (Table 1) | 0.798 | 0.6875 | 1.160 |
| 10000 (standard FKP) | **0.710** | 0.6875 | **1.033** |

At a consistent P₀ the two **agree to 3.3%**. There is no inconsistency, and
therefore no dispersion signal. §27's positive evidence is withdrawn; §26c's and
§27's *negative* results (mean completeness cancels; the deficit does not track
`comp`) are unaffected, as is §27a's finding that the anomaly is LRG-specific —
but §27a should read "LRG-specific in the product n̄·P₀", not "in n̄".

Sanity check that the method is sound rather than broken: the P₀ that would make
s = 1 is 9083 for BGS (Table 1: 9200), 3018 for ELG2 (2900) and 5081 for QSO
(5000) — all within a few percent. Only LRG wants 7050 against 8900.

### The corrected picture

Both DESI probes agree, once P₀ is consistent, that **our LRG2 n̄ is too
high** — by **1.454×** (P_shot = 5229.5 / (V/N) = 3595.47; direct and
P₀-independent) and **1.408×** (V_eff at P₀ = 10⁴; P₀-dependent). They agree to
3%. *(An earlier draft quoted "~1.42×", which is neither figure — it was a gloss
splitting the two and should not be cited as a result.)* A plain normalisation
error, not a weighting subtlety — which is a
better problem to have, being checkable rather than requiring a fibre-assignment
model.

N is not the culprit: 771,894 against DESI Table 1's 771,875. So the excess is
in **V** — the shell volume or the 7500 deg² area. Noted for the chase:
`file_effective_area_deg2` in the LRG slice files is **19,100 deg²** against the
7,500 the pipeline uses. That is a factor 2.5, not 1.42, so it is not a direct
explanation, but the area bookkeeping clearly needs understanding before this
closes.

## §29 — The same n̄ excess is in the BAO pipeline, and it is larger there

`bao/config_space.py` builds n̄ identically — `config_space.py:656` says so
outright ("n̄ is exactly linear in N_design … nbar = N·frac/V_shell at the fixed
frame") — and `XiSigmaGenerator('LRG2').slices.nbar` returns exactly the
shapefit values (2.8571e−4, 2.8297e−4, 2.7663e−4 …) at the same N_fid = 771894.
So the §26/§28 shot-noise excess is **not a shapefit bug**; it is shared.

Because n̄ is linear in N, feeding `N/1.4545` *is* the corrected n̄. Effect on
the BAO σ triplet:

| tracer | σ(D_H) | σ(D_M) | σ(D_V) |
|---|---|---|---|
| BGS | ×1.112 | ×1.112 | ×1.112 |
| LRG1 | ×1.089 | ×1.107 | ×1.101 |
| LRG2 | ×1.096 | ×1.113 | ×1.108 |
| LRG3_ELG1 | ×1.141 | ×1.169 | ×1.162 |
| ELG2 | ×1.241 | ×1.241 | ×1.241 |
| QSO | ×1.264 | ×1.264 | ×1.264 |

Sparse tracers are most sensitive, as expected for a shot-noise-dominated
regime.

### Consequences for two recorded BAO conclusions

- Production under-predicts DESI by a **uniform ~23%** (P/D ≈ 0.72–0.80).
  Applying these factors: LRG 0.76 → ~0.84, ELG2/QSO 0.76 → ~0.95. Roughly half
  the gap on LRG, nearly all of it on the sparse tracers.
- The ξ-covariance deficit (config/bundle 0.66–0.88) is attributed to physical
  non-Gaussian / α_SN effects. As in §26 on the shapefit side, that attribution
  would then be substantially wrong.

### Caveats — do not act on this yet

1. **1.4545 is measured on LRG2 alone.** It is the only tracer with a bundle
   carrying `num_shotnoise`/`norm`. Extending it to all six is an assumption,
   and the sparse tracers — where the effect is largest — are the least
   constrained. This is precisely what the five missing bundles would settle.
2. It would **destroy the uniformity** of the 23% under-prediction, currently
   one of the more striking features of that comparison. Either a clue that the
   real factor is tracer-dependent, or a warning against the assumption.
3. `bao/` is regression-frozen and was **not modified** — this is a read-only
   measurement through the public `XiSigmaGenerator` API.

### §29a — RETRACTION: "correcting n̄ by 1.4545" is not a correction, and the test was malformed

§29 framed `sigma_triplet(N_tracers=N/1.4545)` as *correcting* n̄ and concluded
the BAO 23% gap is roughly half explained. **Both the framing and the test are
wrong.**

**1. It is a fudge factor.** 1.4545 is an unexplained *discrepancy*, not a known
correction — §26a ruled out the V_eff/I₁₂/I₂₂ definition, §26c/§27 ruled out
completeness, §28 ruled out the slice bug, and the cause remains open (three
mutually inconsistent area normalisations, §28). Applying it would be
data-derived, constant in `N_tracers`, and would fit our pipeline to DESI's
number — destroying the independence that makes the comparison meaningful. It is
precisely what this project rejects, and what §26b/§26c argued against twice
before §29 went and did it anyway. Since `N_tracers` is the **design variable**,
rescaling n̄ by it means "asked for N, return σ for N/1.4545", which corrupts
the design mapping itself.

**2. The test does not correspond to the plausible physical fix.** n̄ = N·frac/V.
The leading candidate cause is the volume/area, so a real fix changes n̄ **and**
V_survey together: larger V lowers sample variance (more modes) while lower n̄
raises shot noise, and the two partially cancel. Scaling N alone captures only
the σ-inflating half. The ×1.09–1.26 factors therefore **overstate the effect by
an unknown amount**, and the "closes half the gap on LRG, nearly all on
ELG2/QSO" conclusion is withdrawn.

**What survives from §29:**
- `bao/config_space.py` builds n̄ identically to shapefit — verified, and the
  numbers match exactly. The excess is shared, not a shapefit bug. *(fact)*
- BAO σ are sensitive to n̄ at the ~10–26% level, sparse tracers most.
  *(a sensitivity, not a correction — and an upper bound, per point 2)*

**What does not survive:** any statement about how much of the documented BAO
23% under-prediction, or the 0.66–0.88 ξ-cov deficit, this accounts for. That
needs the *cause* identified, not a ratio applied.

## §30 — Two §22 fallout bugs: changing a default broke callers of the old one

Both found while regenerating the comparison plots, both the same failure mode —
§22 changed a shared name and a default without checking who depended on the old
behaviour.

**1. Duplicate `_REPT_TRACER_PRESET` (loud).** §22 added a second dict of that
name keyed by tracer TYPE, shadowing a pre-existing one keyed by tracer BIN.
`compare_to_desi.py` indexed it directly with bin names → `KeyError: 'LRG1'` for
every tracer but LRG2. Fixed by deleting the stale bin-keyed duplicate and
routing the call site through `default_theory_kwargs`, so there is one source of
truth. **Production unaffected** — the generators always went through
`default_theory_kwargs`, so `v1` training data and the REPT golden baseline are
correct.

**2. `theory="kaiser"` silently meant REPT (SILENT).** `our_forecast` set
`kw = {}` for Kaiser and let `build_shapefit_likelihood` supply the default —
which §22 flipped to REPT. So **both series in every comparison plot were REPT**,
which is exactly what they looked like: two identical curves. Caught only
because the plots were eyeballed and the overlap looked wrong.

Fixed by passing `theory_cls` explicitly for **both** theories. Verified: LRG2
σ(qiso) = 0.00787 (Kaiser) vs 0.01359 (REPT), a factor 1.73, consistent with
§15's documented 1.6–2.1× Kaiser under-reporting.

### Sweep of the other implicit call sites

19 call sites build a likelihood without an explicit `theory_cls`. All the rest
are *intended* to follow the production default (generators, `run_fisher`, the
regress harness, `validate_forecast`, `util.get_pipeline`) — that is the design,
and it is why §22 was a one-line switch. `compare_to_desi` was the only place
that needed a *specific* theory and relied on the default to get it.

### Left as a cleanup item

Stale text, not stale behaviour: `README.md:127–130` ("Fiducial anchor
(2026-07-27, Kaiser…)", "un-windowed Kaiser Gaussian-cov Fisher is expected to
sit on the tight side") and `validate_forecast.py:91` still describe the
forecast as Kaiser in printed output. They compute the right thing and say the
wrong one.

### Lesson

A loud failure (`KeyError`) announced itself; a silent one produced a plausible
plot and survived until a human looked at it. When flipping a default, grep the
callers — the ones that break are less dangerous than the ones that don't.

## §31 — ELG1 must be EXCLUDED from the full-shape 0.8–1.1 bin (defect, not caveat)

DESI 2024 V §2 is explicit:

> for the Full-Shape type of analyses presented in this paper, the ELG bin
> between 0.8 < z < 1.1 (ELG1) **was not included as it failed to pass the
> required tests before unblinding** … ELG1 showed uncorrected systematic
> effects related to fibre collisions … **However, the impact … on the BAO
> measurements was negligible, and for this reason, this bin was included in the
> BAO analysis** … in combination with the high-z LRG bin.

**ELG1 is IN for BAO and OUT for full-shape.** The bin definition is
analysis-dependent, and `tracers.yaml` has only one entry.

### What the pipeline does

`ntracers('LRG3_ELG1','dr1')` = **1,876,187** = LRG3 (859,822) + ELG1
(1,016,365), against DESI full-shape's 859,824 — a factor **2.18**. The n(z)
slices combine both too (`source_file` lists all four ELG and LRG `nz.txt`).

### It fully explains the LRG3_ELG1 scorecard outlier

| N used | σ(qiso)/DESI | σ(qap)/DESI | σ(m)/DESI |
|---|---|---|---|
| combined 1,876,187 | 0.69 | 0.66 | 0.95 |
| **LRG3-only 859,822** | **0.86** | **0.80** | **0.98** |

√(2.18) = 1.477 predicts a naive σ ratio of 0.677 — against the observed
0.69/0.66. Essentially exact. Corrected, the bin sits with LRG1 (0.99/1.01) and
LRG2 (0.81/0.85) instead of being an outlier.

**Knock-on for §16:** "agreement degrades with redshift" rested partly on
LRG3_ELG1 being anomalous. It is not. That leaves ELG2 (0.65/0.58) as the
genuine high-z problem, with QSO middling — a weaker and less monotonic trend
than recorded.

### This was flagged and then reasoned around

`desi_reference.SAMPLE_MISMATCH` and `compare_to_desi._SAMPLE_MISMATCH` both
carried the warning, and §27a excluded the bin from the V_eff fit on those
grounds. Flagging it was not enough: the forecast is still generated, and the
mismatch is a factor 2.18 in N, not a footnote.

### Consequences

1. **`v1` LRG3_ELG1 training data is wrong for full-shape.** It forecasts a
   combined sample DESI cannot measure. If bedcosmo consumes it, the design
   credits ELG1 with growth-rate constraining power DESI explicitly found it
   does not have.
2. **The fix cannot be a `tracers.yaml` edit.** That file is shared with `bao/`,
   which is frozen and where the combined bin is *correct*. The bin definition
   has to become analysis-aware.
3. **A full fix needs CFS.** LRG-only n(z) slices for 0.8–1.1 require re-running
   `parse_desi_nz.py` with `DEFAULT_TARGETS_BY_BIN['LRG3_ELG1'] = ['LRG']`
   (one line) against the raw `*_nz.txt`. Blocked with everything else.

Not fixed here — the design decision (how to express an analysis-dependent bin
without touching frozen `bao/`) is the user's.

## §32 — tracers.yaml is analysis- and release-scoped; LRG3 replaces LRG3_ELG1 for full shape

Implements §31. The raw `*_nz.txt` turned out to be **local** after all
(`~/data/desi/nz_data/`), so the LRG-only slices were never blocked on CFS.

### Schema

`tracers.yaml` gains four optional keys, all documented in its header:

- `analyses` — which analyses a bin belongs to; absent means all
  (back-compatible). `LRG3_ELG1` is now `[bao]`, the new `LRG3` is `[shapefit]`,
  `Lya_QSO` is `[bao]`.
- `components` — sub-samples in `desi_tracers.csv`. `util.ntracers` sums
  `targets × comp × efficiency` over them, because `desi_data.csv` has only the
  BAO combinations (no LRG3 row, only LRG3+ELG1).
- `nz_slices` — slice-file basename when it differs from the bin key.
- `overrides` — per-analysis / per-release deltas, merged as `<analysis>` then
  `<analysis>/<dataset>`. **Wired but unpopulated**: the mechanism exists so a
  DR2 sample change drops in without another refactor, per the DR1-first rule.

`util.get_tracer_config(bin, analysis=None, dataset=None)` and
`util.ntracers(bin, dataset, analysis=None)` take the new arguments; plus
`util.tracers_for(analysis)`.

### Backward compatibility (bao/ is frozen)

With `analysis` omitted the accessors return exactly what they did before.
Verified: all six BAO tracers return identical N, tracer_type, zrange and
f_interloper. Both drivers list tracers explicitly, so the new key cannot leak
into a BAO run, and requesting `get_tracer_config('LRG3','bao')` raises. **No
file under `bao/` was modified** — including `parse_desi_nz.py`, which the new
`shapefit/make_lrg3_nz_slices.py` drives by injecting the bin at runtime rather
than forking the slicing code.

`LRG3_nz_slices.csv`: 15 slices, `slice_fraction` sums to 1.000000, coverage
0.800–1.100, uniform `file_area_deg2` (no §28 boundary anomaly).

### RESULT — and a correction to §31

§31 claimed that correcting the bin would move it to ~0.86/0.80, "in line with
LRG1 and LRG2". **That was from the partial fix** (LRG3-only N while keeping the
MIX HOD and the combined n(z)). The full fix gives:

| | b1p | n_eff | z_eff | σ(qiso)/DESI |
|---|---|---|---|---|
| old LRG3_ELG1 bin | 0.906 | 1.50e−4 | 0.9453 | 0.69 |
| **new LRG3 bin** | **1.344** | 1.44e−4 | **0.9122** | **0.68** |

The driver is **b1, not N or n(z)**: the HOD switch MIX→LRG raises the bias 48%,
and more signal against the same shot noise tightens σ. Both are self-consistent
— b1p/σ8(0.92) gives b_E ≈ 1.77 for the MIX (matching a number-weighted
LRG+ELG1 blend) and ≈ 2.63 for LRG-only. z_eff also moves to 0.9122 against
DESI's 0.919, much closer than the old 0.9453.

Full LRG3 scorecard: **0.68 / 0.66 / 0.73 / 0.73**.

**So §31's knock-on was also wrong.** It said the redshift trend was weaker than
recorded. With the properly-corrected bin the trend is *restored*:

| | LRG1 | LRG2 | LRG3 | ELG2 | QSO |
|---|---|---|---|---|---|
| σ(qiso)/DESI | 0.99 | 0.81 | 0.68 | 0.65 | 0.79 |

§16's "agreement degrades with redshift" stands, with QSO the exception.

### Follow-ups — both done

- **Training data.** Regenerated `LRG3` for both quantities into `v1` (512
  accepted each, 409/103 split) and deleted the four orphaned
  `LRG3_ELG1_{train,test}.npz`. Only that bin was touched — the driver takes
  `--tracers`, so the other 20 files are the originals. Validated: finite, σ>0,
  ρ inside (−1,1), correct target counts. The N_tracers box confirms the sample
  really changed — [4.31e5, 1.29e6] against the old [9.41e5, 2.81e6], i.e.
  0.5–1.5 × 859,822 rather than × 1,876,187.
- **Golden baseline.** Regenerated; its grid now enumerates `LRG3`. 1158 arrays,
  and **two independent dumps compare bit-identical**, same as the previous two
  baselines. (It was briefly installed *before* that check was run — the check
  is the harness's only purpose, so skipping it would have left every later
  dataset's reproducibility assumed rather than established.)
- **Comparison plots** regenerated on the corrected pipeline.

## §33 — RETRACTION: there is no redshift trend, and never was

§16 recorded "agreement degrades with redshift", and §31/§32 argued about
whether the ELG1 fix weakened or sharpened it. **The trend does not exist.**

All six tracers, current pipeline (REPT, LRG3, corrected fiducials):

| tracer | z_eff | n̄P₀ | σ(qiso)/DESI |
|---|---|---|---|
| **BGS** | **0.292** | 2.92 | **0.61** |
| LRG1 | 0.508 | 2.52 | 0.99 |
| LRG2 | 0.704 | 2.48 | 0.81 |
| LRG3 | 0.912 | 1.26 | 0.68 |
| ELG2 | 1.303 | 0.33 | 0.65 |
| QSO | 1.343 | 0.13 | 0.80 |

    corr(ratio, z_eff)   = -0.128
    corr(ratio, nbar*P0) = +0.199

Both consistent with zero. **BGS is a direct counterexample** — the worst
agreement of all six, at the lowest redshift.

### How it survived

§32's table listed LRG1 / LRG2 / LRG3 / ELG2 / QSO — five tracers, omitting the
one that breaks the pattern. Read that way the numbers do fall monotonically
(0.99 → 0.81 → 0.68 → 0.65) and it looks convincing. It is a cherry-pick.

And it was never supported: §16's own scorecard had BGS at 0.62, already the
lowest. The counterexample was in the data from the first time the claim was
made, and it was then repeated through §31 and §32 — including an argument about
whether fixing ELG1 *strengthened* a trend that was not there.

### What is actually true

The ratios scatter 0.61–0.99 with no monotonic dependence on redshift or on
density. Whatever drives the spread is tracer-specific. LRG1 (0.99) and BGS
(0.61) are the extremes and sit adjacent in redshift with similar n̄P₀, so no
smooth function of either variable can separate them.

This does not touch §26–§28: the ~1.45× shot-noise discrepancy is measured on
LRG2 against a DESI data product and stands on its own. What is withdrawn is the
claim that the *residual scatter across tracers* has a redshift explanation.

### Note to self

Four asserted mechanisms failed checks today (V_eff-vs-I₁₂/I₂₂, 1/comp
numerology, weight dispersion, this). Each time the arithmetic was right and the
pattern was imposed. A five-of-six table is a warning sign, not a result.

## §34 — BAO vs shapefit: shared level, unshared scatter (shelved)

Prompted by the observation that the shapefit σ ratios look like the BAO ones.
Recorded and shelved, not pursued.

**Supported — the level is shared.** Mean P/D (our σ ÷ DESI's published σ):

| | mean P/D | range |
|---|---|---|
| BAO σ(D_H/r_s) | 0.803 | 0.722–1.001 |
| BAO σ(D_M/r_s) | 0.756 | 0.678–0.788 |
| BAO σ(D_V/r_s) | 0.781 | 0.708–0.884 |
| shapefit σ(qiso) | 0.757 | 0.610–0.990 |

Two analyses with different estimators, data products and theory landing within
~3% on how much they under-predict DESI. They share n̄, V, the n(z) slices and
the HOD, and little else — so this points upstream, and it is roughly what a
1.45× n̄ error predicts (§26–§28). That lead now has to explain two pipelines.

**Not supported — the per-tracer pattern.** corr(BAO P/D, shapefit qiso P/D) is
+0.727 / +0.063 / +0.562 depending purely on whether DH, DM or DV is paired
against qiso. On n=6 that is noise; the +0.562 quoted earlier carries no weight.
BGS and LRG2 actively disagree between pipelines.

**Caveat that matters for any retry: BGS and QSO are isotropic-only** in DR1
BAO. `_triplet_from_recon_cov` fills a 1×1 covariance by scaling DH/DM/DV
identically ("σ scales DH/DM/DV identically"), which is why both read 0.779
three times. So the DH and DM columns are effectively n=4, not 6 — do not
average or correlate over them without dropping BGS and QSO.

DV is the only column where all six are genuine, and it is also the correct
pairing for qiso (both are the isotropic dilation).

## §35 — The mean emulator emits DESI's `m` (the deviation), not the absolute slope

`MEAN_TARGET_NAMES` keeps the name `m`, but the value is now DESI's Eq. (4.9)
shape parameter:

    P'_lin(k) = P^fid_lin(k) exp[ (m/a) tanh(a ln(k/kp)) + n ln(k/kp) ]

which multiplies the **fiducial** template, so m = 0 is no shape change. The
generator returns m = −4.5e−05 at the DESI fiducial cosmology, as it must.

### Why

- **It is what DESI publishes.** Their Appendix A central values are in this
  convention, so the mean comparison needs no offset. (Their "m + n" label is
  an interpretive relabel of a single varied parameter — §4.9, *"we will vary m
  keeping n fixed. Later, in the interpretation step m can be seen as if it
  were m + n"* — and our `dn` is fixed at 0, verified.)
- **It removes §24 from the interface.** The theory-dependent `m_fid` (REPT's
  attached template reports −0.6699 where the extractor says −0.5775) only
  mattered because something downstream had to subtract a fiducial. Nothing
  does now.
- **It is what desilike varies.** `dm` is the free template parameter.
- **Zero cost to covar.** σ is offset-invariant: σ(m) = σ(dm) exactly.

### The naming trap

An intermediate version renamed the target to `dm`. **That was wrong** —
"dm" appears nowhere in DESI 2024 V, and it collided with our own `sigma_m` /
`rho_*_m`. The confusion is that desilike and DESI use the symbol `m` for
different things:

| | `m` means | value at fiducial |
|---|---|---|
| DESI 2024 V | Eq. (4.9) shape parameter (a deviation) | 0 |
| desilike | absolute log-slope of P_nw at k_p | −0.5775 |

DESI's m **==** desilike's `dm`. So the mean worker reads `extractor.dm` into a
target named `m`, which is documented at both ends rather than left as a trap.

Mean training data regenerated for all six tracers into `dr1/base/mean/v1`.
Note the box now spans m ∈ [−10.4, +3.7] (median +0.45) because the Ω_m prior
reaches shapes far from the fiducial — DESI's measured values are ~0.05, so the
emulator is trained well outside where any real measurement lands.

---

## §36 — The matrix plot's bottom row is a percentage of DESI, not a difference

`plot_covar_matrix`'s third row was `generator − DESI` in raw units. That row is
hard to read for two reasons: the covariance entries span three orders of
magnitude across tracers, so a shared color scale is set by whichever tracer has
the largest σ and everything else washes out; and an absolute ΔC of 3e−3 means
something completely different on the `fσ_r` diagonal (~1e−2) than on a
`q_iso`–`q_ap` off-diagonal (~2e−4).

Now:

    P_ij = 100 * (ours_ij − DESI_ij) / |DESI_ij|

`|DESI|` rather than `DESI` in the denominator, so the sign always reads
"generator above/below DESI" instead of flipping with the sign of the reference
entry. Linear norm ±100% (cov) / ±60% (corr), PuOr, `extend="both"`.

### Where the percentage is undefined

An off-diagonal entry of *either* matrix is proportional to ρ_DESI, so one cut —
`|ρ_DESI| < 0.05` — masks the ill-conditioned cells for both kinds. Those cells
render as a grey box with `--`; the empty lower triangle stays white, which is
a distinction the first attempt lost by setting the colormap's bad color to
grey (masked-outside-triangle and masked-undefined both route through
`set_bad`). Fixed by drawing the grey explicitly as a patch and keeping
`set_bad("white")`.

Only five cells are actually masked in DR1 — `q_iso`–`fσ_r` for LRG1/LRG2/LRG3,
`q_iso`–`q_ap` for QSO, and `fσ_r`–`m` for BGS — where DESI's ρ is 0.01–0.03.

### What it shows

The residual structure is not uniform, which the absolute version hid:

- **Diagonal** (cov): −63% to −3% on σ²(q_iso), i.e. the known σ deficit.
- **`fσ_r`–`m`**: −70% to −103% on all five tracers where it is defined (BGS is
  masked). Our correlation is ≈ 0 (−0.01 to +0.07) where DESI measures +0.23 to
  +0.37. This is the single most consistent
  disagreement in the matrix and it is a *shape* disagreement, not a level one,
  so the shot-noise discrepancy (§26) does not explain it.
- **`q_ap`–`m`**: +36% to +90%, same sign everywhere.
- **`q_ap`–`fσ_r`**: −9% to −30%; ours is the stronger anticorrelation
  (−0.65..−0.73 vs DESI's −0.53..−0.63).

The `q_iso` row percentages on BGS/ELG2/QSO are large (+282%, −148%, +175%) but
that is a sign flip on a small ρ, not a large absolute miss — read those off the
top two rows, not the percentage.

Diagonal cells of the **correlation** percentage are +0% by construction
(1 vs 1); they carry no information and are left in only so the triangle reads
as a matrix.

---

## §37 — The mean plot's AP panels compare against the FIDUCIAL, not the data

`q_iso` and `q_ap` are 1 on our side by construction at the fiducial cosmology
(§35, and the module docstring), so the old panels drew a flat blue line at 1
with DESI's measurement scattered around it. That plots the *ratio* while hiding
both numbers that go into it.

An intermediate version plotted `D_V/r_d` and `D_H/D_M` in absolute units with
three series — DESI measured, Table 11 fiducial, ours. **DESI's measurement does
not belong on this axis.** It is data; whether the universe matches the fiducial
is a statement about DESI, and drawing it beside our prediction invites reading
a cosmological result as a code error. The AP panels now show the generator
against DESI's published fiducial and nothing else. (`fσ_r` and `m` still carry
the DR1 measurement — there the comparison is meaningful, see the docstring.)

The y-axis is therefore the residual `generator / Table 11 − 1` in percent, with
the Table 11 value annotated along the top so the physical number is still
visible (it spans 3–7× across tracers, which is why it cannot be the axis).
Two generator markers separate the two things that can move us off the table:

| marker | evaluated at | isolates |
|---|---|---|
| open circle | DESI's z_eff | distance / r_d convention only |
| filled circle | our own z_eff | that, plus our Fisher-weighted z_eff |

### What the markers do and do not test

Our distances come from the same cosmoprimo `"DESI"` cosmology the pipeline
uses, so this is NOT an independent check of the distance calculation — same
code path. The open markers land on 0 (≤0.13%), which confirms the convention
(D_H, D_M, D_V, r_d definitions) rather than the arithmetic.

The filled-vs-open gap is entirely our **z_eff**, which is Fisher-weighted where
DESI's is volume-weighted:

| | ours | DESI | Δ |
|---|---|---|---|
| BGS | 0.29 | 0.295 | ~0 |
| LRG1 | 0.51 | 0.510 | ~0 |
| LRG2 | 0.70 | 0.706 | −0.9% |
| LRG3 | 0.91 | 0.919 | −1.0% |
| ELG2 | 1.30 | 1.317 | −1.3% |
| QSO | 1.34 | 1.491 | **−10%** |

QSO is the outlier, and the AP panels put a number on what that costs:
**−5.2% in D_V/r_d and +15.9% in D_H/D_M**. `D_H/D_M` falls steeply with z, so a
10% shift in z_eff is amplified. Every other tracer is under 1.6% in both.

This is a real difference in where the bin's constraining power sits — the QSO
n(z) is broad and flat, so Fisher weighting pulls low where n̄P is best while
volume weighting pushes high — not a plotting artifact. It means any QSO
comparison against DESI is being made at a different effective redshift, which
is worth remembering when reading QSO in the σ and covariance plots. Flagged
here; not chased.

## §38 — The AP panels never tested the pipeline; add a check that does

Follow-on from §37, prompted by a simple question: given fiducial cosmology
inputs, does the mean pipeline return exactly 1?

### What the comparison plot actually validates

`plot_mean`'s two AP panels draw

```python
at_z_desi = desi_ref.fiducial_dv_dhdm(z_desi)[idx]
at_z_ours = desi_ref.fiducial_dv_dhdm(z_ours)[idx]
```

Both markers are cosmoprimo's DESI *fiducial* evaluated at a redshift, compared
against Table 11 — which is also a fiducial. The mean pipeline's own output
never enters. So the panels test that our cosmoprimo fiducial reproduces DESI's
published fiducial (<=0.13%), plus the z_eff offset on top. That is a
reference-data check, not a pipeline check, and the panel title oversells it.

Nor can the panels be rewired to do better, because of how q is defined
(desilike `power_template.py`, `BAOExtractor.get`):

    qiso = DV_over_rd / DV_over_rd_fid
    qap  = DH_over_DM / DH_over_DM_fid          # DH over DM, not DM over DH

Numerator and denominator share `self.z`, so at fiducial input q == 1 for ANY
z_eff. q is dimensionless and normalised to the fiducial: the absolute
DV/rd is divided out by construction. Recovering it means multiplying by a
fiducial you fetched from cosmoprimo or Table 11 — circular. z_eff can
therefore never appear in q itself, only in the fiducial multiplied back in.

### But q == 1 is a real, falsifiable assertion

It needs no DESI reference data at all: it says the extractor's varying
cosmology and its fixed fiducial agree when handed the same cosmology. Nothing
in the suite was asserting it, and it is the ONLY test that exercises the mean
path's cosmology mapping. That matters because the two pipelines map cosmology
differently — `_to_mean_extractor_params` assembles `Omega_m` from the omega
basis (including `omega_ncdm`), while the covar path passes `omega_cdm`
straight through. If they diverge, the mean and covar emulators are trained on
different cosmologies and every other check still passes.

### Added: `validate_forecast.py --check mean-ap`

(a) fiducial input, q must be 1; (b) perturbed input, q must equal the same
ratio built directly from cosmoprimo — the AP machinery in the regime the
emulator is actually used in, which the plot cannot reach.

All 18 rows pass. Deviation 4.6e-8 (BGS) to 1.3e-7 (QSO), rising with z.

**What that floor is** (corrected — the first version of this entry blamed the
`omega_cdm -> Omega_m -> omega_cdm` round trip, which is wrong; that mapping is
exact). Interrogating the extractor at QSO:

    parameters   h, n_s, N_ncdm, m_ncdm      rel = 0.000e+00  (bit-identical)
    derived      rs_drag                     +1.05e-08
                 comoving_angular_distance   -9.13e-08
                 efunc                       +1.63e-07
    engine       cosmoprimo.classy.ClassEngine on BOTH sides

The parameters agree exactly, so the mapping is not the source. The floor is
two separately-initialised CLASS instances — `self.fiducial` built once at
`initialize`, `self.cosmo` run per call — requesting different outputs and
therefore interpolating the background off different grids. `efunc` (read off
the background table) is worst; `rs_drag` (a scalar thermo output) is best.
That also explains the rise with z: the grid is coarser there. A parameter
offset would not behave that way.

Corollary: there is no meaningful difference in HOW numerator and denominator
are computed. `BAOExtractor._set_base` is one function called twice, and line
316 (`cosmo = self.fiducial if fiducial else self.cosmo`) is the only branch.
Identical arithmetic, identical engine. The check is therefore an assertion
about the cosmology handed in, and its noise floor is CLASS's interpolation
reproducibility.

Tolerances 1e-5 on both. Placed by negative test, not by taste: injecting the
bug the check exists for (drop `omega_ncdm`, the legacy
`util.to_extractor_params` behaviour) gives 7.1e-4 and fails every row. So the
threshold sits ~70x above the numerical floor and ~70x below the target bug.

### Also: `fiducial="DESI"` is now explicit in `_get_mean_extractor`

It was relying on desilike's default. The default is correct today, but it is
the denominator of every mean label, and this is exactly the `with_now`
footgun again — where the `'peakaverage'` default was silently wrong and
mislabelled sigma ~2x. Made explicit; behaviour unchanged.

### Not changed

The AP panels themselves. They are still worth plotting — reference-data
agreement and the z_eff offset are both things we want to see — but they are
not evidence about the pipeline, and §37's framing of them should be read with
that in mind.

## §39 — Extend the fiducial check to the shape targets: q is blind to n_s and ln10A_s

§38's check asserts qiso == qap == 1 at fiducial input. Scoping that honestly:
it pins one claim, *fiducial in -> fiducial out*, and catches three ways to
break it (FID_SAMPLE drifting from cosmoprimo's DESI, a wrong
`_to_mean_extractor_params`, a changed `fiducial=` on the extractor).

But q is built from distances alone. **It cannot see `n_s` or `ln10A_s` at
all** — neither enters a background integral. So a bug mapping either through
the omega basis passed §38 clean, and two of the four mean targets had no
fiducial assertion on them.

`m` and `f_sigmar` have the identical self-consistent form: the extractor
stores `m_fid` and `f_sigmar_fid` at init, exactly parallel to
`DV_over_rd_fid`, so at fiducial input `dm` must be 0 and
`f_sigmar / f_sigmar_fid` must be 1.

### Floors, and why they are looser

    tracer      dm        f_sigmar/fid - 1
    BGS      -7.83e-05        -6.47e-05
    LRG1     -4.87e-05        -4.01e-05
    LRG2     -4.46e-05        -3.67e-05
    LRG3     -1.83e-05        -1.48e-05
    ELG2     -1.86e-05        -1.51e-05
    QSO      -2.34e-05        -1.91e-05

~1e-5 to 1e-4, three orders looser than q's 1e-7, worst at low z and NOT
monotonic — so this is the de-wiggled P(k) and the numerical log-slope at kp,
a different numerical path from §38's background-grid floor. Physically
irrelevant: DESI's sigma_m is 0.03-0.09, so 8e-5 is ~0.1% of an error bar.

`dn` is exactly 0 on every tracer (n_s passes straight through).

### Sensitivity, measured on LRG3

    ln10A_s +0.1%   dm unchanged        f_sigmar/fid - 1  +1.5e-03
    n_s     +0.1%   dm +9.4e-04         f_sigmar/fid - 1  +1.1e-03

`f_sigmar` is the ONLY one of the four that moves with `ln10A_s` — amplitude
does not change a slope, so `dm` is flat against it. Without the f_sigmar row
the ln10A_s mapping has no test anywhere in the suite.

Tolerance 5e-4: ~6x above the floor, and a 0.1% parameter error lands 2-3x
above it, so the check bites at roughly the 0.05% level. Looser than q's 1e-5
because the floor is, not because the requirement is weaker.

24/24 rows pass.

## §40 — Pin the fiducial in ABSOLUTE terms; ratios cannot see it move

Closes the gap §38/§39 left open, and ends the fiducial-check thread.

Every assertion in `check_mean_ap` is a ratio of the varying cosmology to the
fiducial. Anything that moves BOTH sides together cancels exactly and passes:

  - cosmoprimo repointing the `DESI` alias. It is literally an alias --
    `DESI = AbacusSummitBase` (fiducial.py:264) -> `AbacusSummit(name='000')`
    -- and the same module already ships `DESIDR2Flatw0waCDM` with materially
    different values (Omega_m 0.3192, w0 -0.754, wa -0.857);
  - a different Boltzmann engine;
  - a different precision setting. `AbacusSummitBase` takes `precision=None`
    and documents `precision='base'` as materially different.

Any of those silently redefines every mean training label, because the labels
ARE ratios to this object. This is not hypothetical: cosmoprimo was upgraded
in place (1b100803), and we have already been burned once by trusting an
upstream default, when `with_now='peakaverage'` mislabelled sigma ~2x.

### Added: `validate_forecast.py --check fiducial-id`

Recorded 2026-08-02 against cosmoprimo 1b100803:

    omega_cdm 0.1200000000    n_s       0.9649000000   rs_drag 99.0844267934
    omega_b   0.0223700000    m_ncdm    0.0599999193   sigma8   0.8076353990
    h         0.6736000000    N_ncdm    1.0            engine  classy.ClassEngine
    ln10A_s   3.0363942553    N_eff     3.0459982215
    tau_reio  0.0544000000    w0/wa     -1.0 / 0.0

Inputs at 1e-8 (definitional), derived scalars at 1e-6 (CLASS jitter, but
tight enough that a precision or engine change shows). 14/14 pass at 1e-11 or
better.

### Known, not fixed: FID_SAMPLE carries a rounded ln10A_s

`validate_forecast.FID_SAMPLE` has `ln10A_s = 3.036394`; cosmoprimo's DESI is
`3.0363942553`. 8.4e-8 relative — two orders below the §39 shape floor, so
nothing measurable, and it is NOT the source of any floor reported there.

Deliberately not corrected: FID_SAMPLE feeds the bit-exact
`np.array_equal` goldens, so a 1e-8 shift would break every one of them for no
physical gain. Align it at the next golden regeneration, or leave it.

### Where the fiducial actually comes from (the question that started this)

  - mean extractor: `fiducial="DESI"` — a bare string, fully built-in, we pass
    NOTHING. This is why q != 1 off-fiducial and the labels carry AP signal.
  - covar template: `fiducial=("DESI", dict(theta_cosmo))` — the tuple form,
    "(name, dict of parameters to update)". The built-in overridden by OUR
    sample, so q == 1 identically and only the Fisher curvature is meaningful.
  - `FID_SAMPLE`: a THIRD encoding, our own literal.

So "the DESI fiducial" is written down twice independently. §38's q == 1 is
best understood as the assertion that those two agree; §40 is the assertion
that cosmoprimo's copy has not moved.

## §41 — `fiducial-id` promoted to an actual unit test

§40 added the check but left it manual, which undercut its whole point: its
value is catching a change *nobody in this repo made*, and a check you have to
remember to type is the wrong shape for that.

Added `tests/test_fiducial_identity.py`, the repo's first real test. It calls
`validate_forecast.check_fiducial_identity` rather than restating the numbers,
so the CLI and the test cannot drift apart on what the fiducial is. A second
test asserts `FID_SAMPLE` and the recorded cosmoprimo values agree to 1e-6 —
admitting the ln10A_s rounding §40 documented, and nothing larger.

Only this check was promoted. The rest of `validate_forecast.py` needs CLASS
runs over six tracers; `fiducial-id` is 3.2 s of assertions on constants.

Verified by negative test: perturbing the recorded `h` to 0.68 fails with
`h 0.6800000000 0.6736000000 -9.4e-03 <-- FAIL`, naming the parameter.

### Repo notes

- **`test_cov_scaling.py` is not a test.** It is an argparse plotting CLI that
  happens to carry the `test_` prefix, and pytest fails collecting it. Hence
  `testpaths = ["tests"]` plus `norecursedirs` in pyproject.toml — `pytest`
  from the repo root now works.
- pytest was not in the emulator env. Installed after a dry run confirmed it
  adds only `iniconfig`, `pluggy`, `pytest` and upgrades nothing (the env is
  pinned: desilike 4cfd6bec, cosmoprimo 1b100803). Declared as the `dev`
  optional-dependency; no pipeline needs it.
- Still no CI. The test runs on demand.

## §42 — z_eff depends on N_tracers (and on cosmology): both pipelines fixed

Prompted by a direct question: should the mean values depend on N_tracers?
They should, and neither pipeline was doing it.

### Why N moves z_eff at all

The FKP weight is not linear in n̄. With `w_i = n̄_i V_i / (1 + n̄_i P₀)`,
scaling n̄ -> alpha·n̄ leaves alpha in place, because slices at different
densities respond differently. Both limits ARE alpha-independent:

    n̄P << 1  ->  w -> alpha·n̄V,  alpha cancels  ->  NUMBER-weighted mean
    n̄P >> 1  ->  w -> V/P₀,      n̄ drops out    ->  VOLUME-weighted mean

so z_eff slides between them. Adding galaxies saturates the dense slices first
(they cross into n̄P >> 1 and stop gaining weight -- extra galaxies where you
already have plenty add little information) while sparse slices keep gaining,
so weight migrates toward the sparse end.

The effect is therefore largest where the bin STRADDLES n̄P ~ 1, NOT where the
bin is widest:

    tracer   n̄P range      spread   dz over [0.5, 1.5] x N_dr1
    LRG3     0.70-5.66      8.0x       +1.22%   <- only one crossing n̄P = 1
    ELG2     0.89-2.15      2.4x       +0.67%
    BGS      4.02-5.18      1.3x       +0.36%
    QSO      0.15-0.22      1.5x       +0.10%   <- WIDEST bin (dz = 1.3), but
    LRG1     5.12-5.46      1.1x       -0.02%      uniformly shot-noise
    LRG2     5.08-5.74      1.1x       -0.01%      limited, so alpha cancels

QSO is the instructive case: Δz = 1.3 and almost no N-sensitivity, because
n̄P ≈ 0.2 everywhere. LRG3 has Δz = 0.3 and moves twelve times more.
LRG1/LRG2 move the other way because their n(z) RISES across the bin, putting
the number-weighted mean above the volume-weighted one.

### Three treatments, none of which agreed

    pipeline    cosmology dep.        N dep.
    mean        FROZEN at fiducial    none
    covar       per sample            none
    correct     yes                   yes

The covar path took `N_tracers`, did the V_eff -> n_eff root-find with it, and
then computed z_eff from the unscaled file density -- internally inconsistent.
The mean path froze z_eff entirely, so mu and C of the SAME per-tracer Gaussian
likelihood were evaluated at different redshifts. Cosmology dependence across
the prior box, which the mean was discarding:

    BGS  -0.74%..+0.65%   LRG1 -0.19%..+0.19%   LRG2 -0.11%..+0.12%
    LRG3 -0.13%..+0.16%   ELG2 -0.16%..+0.21%   QSO  -0.84%..+1.08%

Note these are COMPLEMENTARY to the N effect: N dominates for LRG3, cosmology
for QSO and BGS. Neither is negligible relative to the other.

### Changes

`bao/core.py`: `_nz_scale_factor(tracer_bin, n_tracers, dataset)` returning
alpha = N/N_dataset; `_desi_z_eff_from_nz` and the `fisher_veff` branch both
apply it; `n_tracers`/`dataset` threaded through `_compute_z_eff_from_nz` and
both call sites (`build_bao_likelihood`, `compute_pipeline_sigmas`).
`n_tracers=None` restores the old behaviour exactly.

`shapefit/core.py`: same through `_fs_compute_z_eff`.

`shapefit/fourier_space.py`: the mean worker derives z_eff per sample from
cosmology + N_tracers. Extractor cache quantized to 1e-4 in z with FIFO
eviction at 16 entries -- per-sample z_eff would otherwise never hit the cache
AND grow without bound, and the mean path already holds ~0.5 GB RSS/worker.
Quantization is 0.01% in z -> ~0.002% in f_sigmar, three orders under the
emulator's own median error.

`shapefit/generate_mean_data.py`: **N_tracers is now a mean-emulator input**,
bounds from `ntracers_range` (never hardcoded, bao S33n). `--z-eff` still pins.

### Measured impact

Mean labels, over [0.5, 1.5] x N_dr1 at the fiducial cosmology:

    LRG3  f_sigmar 0.438254 -> 0.436993   (-0.29%)
    QSO   f_sigmar 0.374710 -> 0.374546   (-0.04%)

qiso and qap stay EXACTLY 1 regardless of N, as the ratio structure requires
(same z top and bottom). So the whole N-dependence of the mean lands on
f_sigmar, and m at the 1e-7 level.

Covar sigmas move as expected with the corrected z_eff; LRG3 z_eff now tracks
N (0.9324 / 0.9399 / 0.9439 at 0.5/1.0/1.5 x N_dr1).

### Why this is worth the interface change

All of it is <=0.3% on f_sigmar against DESI's 4-10% sigma, so it invalidates
nothing. The reason to fix rather than document is that the N piece varies
ALONG THE DESIGN AXIS. A constant bias cancels when bedcosmo compares two N
values; an N-dependent one does not, and comparing N values is the entire
question the emulator exists to answer.

### Consequences

- Goldens invalidated (bit-exact) -- both bao and shapefit. Regenerate.
- shapefit mean training data must be regenerated with the new input vector;
  covar too (already pending from the §36 z_eff convention change, so this
  costs one regen rather than two).
- bedcosmo: the mean emulator's input vector gains N_tracers, so models.yaml
  and `_build_emulator_input`'s whitelist need it. NOT yet done.
- bao Fourier sigmas change; bao CONFIG SPACE IS UNAFFECTED, since it pins
  z_eff to the DESI bundle and never reaches this path. Production BAO for
  bedcosmo is config space, so it is insulated.

### Caveat on the model

"More tracers = uniform rescaling of n(z)" holds the SHAPE fixed. Realistically
deeper observation also shifts the shape (more high-z objects), which would
move z_eff further. The numbers above are the conservative version.

## §43 — All six full-shape bundles fetched; §27a's "LRG-specific" n̄ deficit is REFUTED

### The blocker is gone

All six `likelihood_spectrum-poles-rotated_syst-hod_*_thetacut0.05.h5` are now in
`~/data/desi/bao_dr1/likelihoods/`. The CFS path, previously only guessed:

```
/global/cfs/cdirs/desi/public/dr1/vac/dr1/full-shape-bao-clustering/v1.0/data/likelihood/
```

LRG2's fetched copy is **md5-identical** to the pre-existing local one, which
validates the transfer of the other five. `compare_to_desi.py:_FS_BUNDLES` was
hardcoded to LRG2 (written when that was all we had); it is now derived from
`_DESI_SAMPLE`, so the two cannot drift apart, and absent files drop out
silently as before.

Access notes for next time — `data.desi.lbl.gov` and `portal.nersc.gov` are both
Spin-backed and stay down for the whole outage; the NOIRLab mirror is up but
carries only `spectro/`, no `vac/`. The DTNs stay up when Perlmutter is down
(they front CFS). NERSC firewalls **outbound** ssh from the DTNs, so you must
PULL from entropy, not push. `dtn01` resolves IPv6-only.

### The measured shot noise

`observable/spectrum/0/{norm, num_shotnoise}` — the covariance files carry
`1`/`0` placeholders, only the bundles have the real values.

| bin | norm A | num_shotnoise S | P_shot = S/A |
|---|---|---|---|
| BGS | 6.974617 | 39916.47 | 5723.11 |
| LRG1 | 5.702207 | 28975.91 | 5081.53 |
| LRG2 | 8.900322 | 46544.19 | 5229.50 |
| LRG3 | 11.988125 | 114768.89 | 9573.55 |
| ELG2 | 62.459913 | 667820.14 | 10691.98 |
| QSO | 14.409514 | 682678.92 | 47376.96 |

### 🔴 §27a was wrong: the deficit is universal, not LRG-specific

`s ≡ Pshot_ours/Pshot_DESI` is the n̄ rescale that reconciles us with DESI.

| tracer | z_eff | s (P_shot) | s (V_eff, §27a) | comp |
|---|---|---|---|---|
| BGS | 0.296 | 0.549 | 0.987 | 0.636 |
| LRG1 | 0.510 | 0.699 | 0.792 | 0.693 |
| LRG2 | 0.706 | 0.699 | 0.798 | 0.693 |
| LRG3 | 0.922 | 0.752 | — | 0.693 |
| ELG2 | 1.326 | 0.800 | 1.041 | 0.352 |
| QSO | 1.484 | 0.773 | 1.016 | 0.874 |

**LRG mean 0.717, non-LRG mean 0.707 — a difference of 0.009.** Every tracer is
low, at s = 0.712 with 11.5% scatter. §27a's "LRG-specific and ~20%, with BGS /
ELG2 / QSO within 4%" was an artifact of using V_eff, which **saturates where
n̄P ≫ 1 and is therefore blind to the sparse tail that sets shot noise**. §27
anticipated this ("V_eff is the weak probe... a null result cannot refute
dispersion, only fail to confirm it") — it turns out V_eff did not merely fail
to confirm, it pointed the wrong way. The V_eff − P_shot gap is **positive for
all five comparable tracers** (mean +0.223, max +0.438 on BGS), exactly the
signature of that blindness.

### What it is, and is not

- **Not completeness**: corr(s, comp) = −0.127, consistent with zero. Fourth
  independent strike after §26c, §27 and §27a — and the first from the sharp
  probe rather than a plausibility argument.
- **Tracks z_eff**: corr = **+0.869**, monotone apart from QSO. Worst at low z
  (BGS 0.549), approaching 0.8 by ELG2. The defect is in the **redshift
  behaviour of the FKP V_eff→n_eff mapping**, not in any per-tracer catalog
  property.

⚠️ Do **not** close this with a fitted per-tracer or global n̄ rescale. That is
precisely the fudge factor policy forbids. The z-trend is the lead to chase.

Speculative and NOT established: the BAO forecast's uniform ~23% σ
under-prediction (P/D ≈ 0.72–0.80) spans nearly the same range, and both would
follow from n_eff being too high. Untested.

## §44 — `W C Wᵀ` is invalid for the Fourier window (and valid for config space)

> ⚠️ **The covariance ratios below are Kaiser-era and will not reproduce on
> HEAD.** `--check cov` ran Kaiser unconditionally until the §96 fix, and
> §85/§87 later changed n(z). Both moved these numbers. See §96 for the
> current table and for why the two causes must not be conflated.

### The observation

`--check window` on all six tracers. Engine control (analytic vs desilike, same
grid, no window) is 0.99–1.09 everywhere, so the window/no-window differences
are the window and not the engine swap.

| tracer | unwindowed | windowed | offdiag ours/DESI |
|---|---|---|---|
| BGS | 1.111 | 0.266 | 0.391 |
| LRG1 | 2.332 | 0.574 | 0.565 |
| LRG2 | 2.038 | 0.510 | 0.537 |
| LRG3 | 1.768 | 0.608 | 0.476 |
| ELG2 | 0.836 | 0.320 | 0.403 |
| QSO | 0.726 | 0.344 | 0.205 |

Windowing drops our covariance by 3.3× on average, landing at 0.44 of DESI's
with only 43% of its bin-to-bin correlation. Both symptoms at once.

Note §19's headline **0.815 for LRG2 is superseded** — the post-damping-fix
value is 2.05 → 0.512, and we reproduce 2.038 → 0.510.

### Ruled out, cheaply

- **Survey area**: `DATASET_AREAS["dr1"] = 7500`, and our geometric volumes
  reproduce by hand (LRG2 2.775 vs 2.85 Gpc³/h³). Not it.
- **Window normalization**: `W @ 1` = 0.9418 / 1.0345 / 1.0190 / 0.9688 on the
  monopole block. Properly normalized. Not it.
- **The 3 zeroed systematic columns**: fixed templates with free amplitudes
  carry no variance, so dropping them cannot bias the covariance. §19's "mildly
  optimistic" remark applies to the theory/derivative side at the Fisher stage,
  not here.
- **Sub-fundamental binning of `C_kin`**: `C_kin` IS exactly diagonal
  (max off-diag corr `0.000e+00`) on a Δk = 0.001 grid whose bins are 4.5×
  narrower than LRG2's fundamental 2π/L = 0.0045. Looks damning, **is not**:
  block-averaging the theory grid gives 0.5103 → 0.5069 (×2) → 0.4955 (×5), a
  no-op. `fkp_analytic_cov` sets `dk = mean(diff(k))`, so the 1/δ variance
  scaling exactly compensates the independence assumption. Algebra: 5 independent
  fine bins give `5w²·(5V_coarse)`, one correlated coarse bin gives
  `(5w)²·V_coarse` — identical.

### The actual defect

| | theory Δ | obs Δ | bin ratio | M_eff | suppression |
|---|---|---|---|---|---|
| **bao config-space** (LRG2, QSO) | 1.00 Mpc/h | 4.00 | 4.00 | **4.00** | **1.000** |
| **shapefit Fourier** BGS | 0.001 h/Mpc | 0.005 | 5 | 17.8 | 0.282 |
| LRG2 | | | 5 | 19.1 | 0.262 |
| ELG2 | | | 5 | 13.5 | 0.371 |
| QSO | | | 5 | 10.5 | 0.477 |

`M_eff ≡ (ΣW)²/ΣW²` is the effective number of theory bins each observable bin
draws on. In Fourier it is **2–4× the observable bin width**, so a diagonal
`C_theory` picks up `ΣW² = (ΣW)²/M_eff` and the variance is suppressed by
≈ 5/M_eff. That is an **artifact**: the window redistributes modes, it does not
create independent ones. The mode count in an observable bin is set by the
survey volume and the bin width, not by the kernel width.

It also explains the second symptom — a diagonal `C_theory` has no correlation
to propagate, hence the 0.43 off-diagonal.

Underlying reason: `fkp_analytic_cov` reduces, for uniform n̄, to
`2(P + 1/n̄)²/N_modes` (the `I` integrals supply the volume; `bin_factor/V =
1/N_modes`). So `C_box` is already the covariance of the FKP estimator `P̂` —
and `P̂` is itself window-convolved, normalized by the same `I22`. Applying `W`
convolves a **second** time.

### ✅ Production BAO is NOT affected

`bao/config_space.py:442` uses the same `W @ C_theory @ W.T` pattern, but its
window is an **exact 4:1 rebinning**: M_eff = 4.00 matching the bin ratio to the
decimal, row sums exactly 1.0000, suppression exactly 1.000. Block-averaging is
the correct operation for a diagonal covariance. The same code pattern is valid
there and invalid here because the correlation-function window is a local rebin
while the Fourier full-shape window is a genuine mode-mixing kernel — which is
why the analogy did not catch it.

### What this leaves

The correct Gaussian baseline for shapefit is the FKP covariance on the
**observable grid** — the "unwindowed" column above, which was never the naive
comparison it was first labelled. Against DESI, Gaussian-only should sit a
little below 1 (the non-Gaussian remainder is the rest). ELG2 (0.836) and QSO
(0.726) are already about right. **The three LRG bins sit at 1.77–2.33, a factor
~2.5 spread from the others**, and that is the open question.

⚠️ **See §45 — the above "1.77–2.33 for the LRG bins" is NOT established as a
physical defect.** DESI's covariance sits below the cosmic-variance floor on the
same tracers, so part or all of that ratio is an unresolved property of the
comparison, not of our covariance. Do not chase a physical LRG explanation
before reading §45.

## §45 — DESI's covariance sits BELOW the cosmic-variance floor; §44's LRG claim is withdrawn

> ⚠️ **SUPERSEDED IN PART BY §56.** The headline claim below — that DESI's
> covariance is anomalous — overstates what the evidence supports. The floor it
> is measured against rests on two assumptions this section never tested. Read
> §56 before acting on anything here.
>
> ⚠️ **And its covariance ratios are Kaiser-era, so they will not reproduce
> on HEAD.** `--check cov` ran Kaiser unconditionally until the §96 fix, and
> §85/§87 later changed n(z). Both moved the per-tracer numbers below
> (2.275 / 3.410 / 3.139 / 2.867 / 1.497 / 1.166). See §96 for the current
> table and for why the two causes must not be conflated. The k-SHAPE
> claims here do survive.

### What was chased, and eliminated

§44 closed by calling the LRG bins' 1.77–2.33 "the open question". Four candidate
causes were tested and **all four are dead**:

1. **n(z) slice volumes.** `Σ Vᵢ / V_geom = 1.000` and `Σ n̄ᵢVᵢ / N_dr1 = 1.000`
   for all six tracers, exactly. The slices are self-consistent.
2. **SSC.** 0.0006 (QSO) to 0.098 (BGS) of our diagonal. Removing it entirely
   leaves 2.05–3.15 against the plain covariance. Not the driver.
3. **Rotation / θ-cut.** Against the PLAIN (unrotated, no θ-cut) covariance the
   ratios are *worse*, not better: 2.275 / 3.410 / 3.139 / 2.867 / 1.497 / 1.166.
4. **Normalization convention.** The plain covariance files carry `norm = 1`,
   `num_shotnoise = 0` — but these are "already applied" markers, NOT raw-unit
   flags. Bundle P0 / plain P0 on matched k is 0.921 / 1.072 / 0.952
   (BGS/LRG2/QSO), where raw units would demand 1/norm = 0.143 / 0.112 / 0.069.
   Both files are in the same normalized units.

### The actual finding

`N_from_cov ≡ 2(P₀+P_shot)²/Var` is the independent-mode count DESI's covariance
behaves as if it had. As a multiple of the survey's own `V k²Δk/2π²`:

| tracer | k=0.048 | k=0.098 | k=0.198 |
|---|---|---|---|
| BGS | 3.08 | 3.55 | 3.87 |
| LRG2 | 2.77 | 2.97 | 2.79 |
| QSO | 1.91 | 2.02 | 2.09 |

**Flat in k** across a 4× range (LRG2: 2.77 / 2.97 / 2.79). A physical effect
would carry k-structure; a flat offset is a normalization.

And the level is impossible: a covariance cannot behave as if it had 2–4× more
independent modes than the survey volume supports. That is below the
cosmic-variance floor. Worse, the floor quoted here is itself conservative —
with RSD, `Var(P₀) = 2/N ∫dμ/2 [P(k,μ)+1/n̄]² ≥ 2(P₀+1/n̄)²/N` by Jensen — so the
true floor is higher and the violation larger. Solving for an area that would
rescue it needs ≥ 22,000 deg², against DR1's 7500 and DESI's 14,000 final.

The violation is confined to the **cosmic-variance-dominated** tracers. It scales
with n̄P: QSO (n̄P = 0.21) sits at 1.9–2.1, ELG2 (0.63) between, the dense LRG/BGS
bins (2.7–4.8) at 2.8–3.9. In the shot-noise-dominated limit the discrepancy
nearly vanishes — which is also why the bundle covariance gives a *physical*
V_implied/V_geom of 0.99 / 1.06 for ELG2/QSO and 1.29–1.82 for BGS/LRG.

### Consequence

**§44's LRG claim is withdrawn.** Our covariance reproducing ~2–3× DESI's on the
dense bins cannot be attributed to a defect on our side while DESI's own
covariance is below the floor by a comparable factor on the same bins. The two
observations are the same unexplained number seen from opposite ends.

Working rule until this is resolved:
- The **bundle** covariance is the only internally consistent reference (real
  `norm`/`num_shotnoise`, physical V_implied for the sparse tracers). The plain
  covariance files are unusable for absolute levels.
- Do **not** tune anything against these ratios, and do not build a physical
  story for the LRG bins on them.

### The check that bypasses all of this

`--check compressed` compares against DESI 2024 V Appendix A's **published**
constraints on the compressed parameters. That needs no covariance surgery, no
window, no volume rescaling — and it is the number that actually matters for the
emulator. It should be the arbiter, not the element-by-element covariance ratio.

### The arbiter, run

`--check compressed` against DESI 2024 V Appendix A, ours/DESI:

| tracer | σ(qiso) | σ(qap) | σ(fσ_r)/fσ_r | σ(m) |
|---|---|---|---|---|
| BGS | 0.61 | 0.95* | 0.67 | 0.67 |
| LRG1 | 0.99 | 1.01 | 1.03 | 1.07 |
| LRG2 | 0.81 | 0.85 | 0.91 | 0.87 |
| LRG3 | 0.69 | 0.67 | 0.73 | 0.73 |
| ELG2 | 0.65 | 0.58 | 0.54 | 0.87 |
| QSO | 0.78 | 0.81 | 0.75 | 0.94 |

*DESI warns BGS α_AP is prior-dominated (flat 0.8–1.2), so its σ(qap) is a prior
width, not a measurement.

**0.54–1.07, mostly 0.65–0.95** — where a Fisher forecast at the truth belongs
against an MCMC posterior. LRG1 is 0.99–1.07.

🔴 **RETRACTED.** This does NOT settle §45. The argument assumed our σ would
otherwise equal DESI's published σ — but those are MCMC posterior widths with
nuisance marginalization, and a Fisher forecast at the truth is inherently
tighter. The two comparisons do not share a denominator.

Chaining them properly (`--check sigma` gives σ_ours(our C)/σ_ours(DESI C);
`--check compressed` gives σ_ours(our C)/σ_DESI_pub):

| tracer | cov ratio | √(cov ratio) | measured σ swap | ours/pub | with DESI's C |
|---|---|---|---|---|---|
| BGS | 1.111 | 1.054 | 1.114 | 0.725 | 0.651 |
| LRG1 | 2.332 | 1.527 | 1.300 | 1.025 | 0.788 |
| LRG2 | 2.038 | 1.428 | 1.279 | 0.860 | 0.673 |
| LRG3 | 1.768 | 1.330 | 1.267 | 0.705 | 0.556 |
| ELG2 | 0.836 | 0.914 | 0.946 | 0.660 | 0.698 |
| QSO | 0.726 | 0.852 | 0.952 | 0.820 | 0.861 |

Columns 3 and 4 agree: **the covariance ratio is real and propagates into σ as
expected**. Column 6 — our Fisher with DESI's own covariance against DESI's
published MCMC — is 0.56–0.86, a normal Fisher-vs-MCMC gap. So "our covariance
is 2× large" and "our σ are tighter than published" are fully consistent, and
the σ comparison never refuted anything.

Correlation structure is broadly right — `qap–f_sigmar` −0.65…−0.73 against
DESI's −0.53…−0.63 on every tracer, `qiso–qap` +0.22…+0.28 vs +0.21…+0.24 on the
LRG bins. Two genuine weaknesses, both small and both worth revisiting only after
the above is resolved: we under-predict `f_sigmar–m` (+0.01…+0.07 vs DESI's
+0.24…+0.37), and several near-zero correlations disagree in sign (|ρ| < 0.1,
where a Fisher-vs-MCMC sign flip is not meaningful on its own).

### §45a — the covariance ratio is fully accounted for by ONE anomaly

> ⚠️ **The covariance ratios below are Kaiser-era and will not reproduce on
> HEAD.** `--check cov` ran Kaiser unconditionally until the §96 fix, and
> §85/§87 later changed n(z). Both moved these numbers. See §96 for the
> current table and for why the two causes must not be conflated.

Chaining the implied-volume numbers removes the need for two separate stories.
For LRG2 against the bundle covariance:

- ours implies **0.917** of the survey's mode count (just below 1, as FKP
  weighting requires)
- DESI's implies **1.818**
- predicted ratio 1.818 / 0.917 = **1.98**; measured **2.038**

That reproduces the whole excess. There is **one** anomaly, not two: our
covariance sits where a Gaussian FKP calculation should, and DESI's sits below
the cosmic-variance floor. The "LRG excess" is not a defect on our side, and
§44's framing of it as one was wrong.

### Table 1's V_eff is in Gpc³, NOT (Gpc/h)³

A trap worth recording. DESI 2024 V Table 1 prints `Veff [Gpc3]` while printing
`P0 [(h⁻¹Mpc)³]` in the adjacent column. Read naively in (Gpc/h)³ it gives
V_eff/V_geom = 1.80 / 1.45 / 1.44 for BGS/LRG1/LRG2 — impossible, since
V_eff = ∫[n̄P/(1+n̄P)]²dV ≤ V, and alarming because those are exactly the three
bins with the covariance excess. Multiplying by h³ = 0.306:

| tracer | V_eff (Gpc/h)³ | V_geom | ratio |
|---|---|---|---|
| BGS | 0.52 | 0.944 | 0.55 |
| LRG1 | 0.79 | 1.791 | 0.44 |
| LRG2 | 1.22 | 2.775 | 0.44 |
| LRG3 | 1.53 | 5.733 | 0.27 |
| ELG2 | 0.83 | 12.392 | 0.067 |
| QSO | 0.46 | 32.294 | 0.014 |

All ≤ 1, monotonically ordered by sparsity. **Our geometric volumes are correct**
and the paper confirms the ~7,500 deg² footprint. Do not re-derive an area from
Table 1 without the h³.

### Still open

Why DESI's covariance sits below the Gaussian floor. Note the floor should
arguably be computed with V_eff (0.44 V_geom for LRG2), not V_geom, which makes
the expected variance *larger* and the violation *worse* — so the resolution is
not a volume choice. Unresolved; do not tune against these ratios meanwhile.

### Provenance of the published constraints — verified

`desi_reference._SF` and `_T11` were hand-transcribed and are now checked
against arXiv:2411.12021 directly (`pdftotext -layout`). All **84** `_SF` values
(6 tracers × 4 data-vector + 10 covariance entries) match verbatim AND
positionally — the stored sequence is an exact prefix of the numbers in each
tracer's own Appendix-A section, which rules out transposition, the failure mode
presence-only matching would miss. All six `_T11` rows confirmed with their
z_eff row headers. The paper PDF is not in the repo; re-fetch from arXiv if this
needs redoing.

## §46 — §43 RETRACTED: the shot-noise deficit is a NORMALIZATION convention, not physics

### What §43 claimed, and why it was wrong

§43 concluded the FKP `V_eff → n_eff` mapping mis-sets the shot-noise floor
(`s = 0.712`, tracking z_eff at r = +0.869) and called the z-trend "the lead to
chase". **There is no physical deficit.** The mapping is fine, our n(z) is fine,
and the z-trend was the normalization ratio's tracer ordering in disguise.

Established with the DR1 LSS catalogues (v1.5) read directly on CFS at
`/global/cfs/cdirs/desi/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5/`.
Galaxy counts in our z-bins match `N_dr1` **exactly** (LRG1 506911, LRG2 771894,
LRG3 859822, ELG2 1415707; BGS +26, QSO +179), independently confirming our
sample definitions and the §31 LRG-only LRG3 bin.

### The authority: DESI 2024 II (arXiv:2411.12020) §10, Eqs. (10.5)–(10.6)

```
A  = (alpha_R / dV) * sum_cells n_D,i n_R,i      dV^(1/3) = 10 Mpc/h  (FIXED)
N0 = (1/A) [ sum_D w_D,i^2 + alpha_R^2 sum_R w_R,i^2 ]
alpha_R = sum w_d / sum w_r        (by WEIGHT, not by count)
```

So the bundle's `num_shotnoise` is the bracket and `norm` is A.

**Shot noise: CONFIRMED to 42 ppm.** Reconstructed from the catalogues for LRG2:
46546.14 vs the bundle's 46544.19. alpha-by-count gives 46519.7 (5.3e-4), an
order of magnitude worse — the paper's alpha-by-weight is right. We compute S
exactly as DESI does.

**Norm: a MESH quantity, not a particle sum.** No particle-sum variant could ever
have matched, which is why guessing variants was the wrong approach. Measured
`A_naive = sum_data NX w w_fkp^2` against the bundles:

| bin | A_naive | A_DESI | ratio | required inflation | residual |
|---|---|---|---|---|---|
| LRG1 | 8.3182 | 5.7022 | 1.4588 | 1.438 | **1.014** |
| LRG2 | 12.8853 | 8.9003 | 1.4477 | 1.454 | **0.996** |
| LRG3 | 16.9079 | 11.9881 | 1.4104 | 1.436 | **0.982** |
| ELG2 | 77.1786 | 62.4599 | 1.2356 | 1.221 | **1.012** |
| QSO | 17.3144 | 14.4095 | 1.2016 | 1.257 | **0.956** |
| BGS | 8.9518 | 6.9746 | 1.2835 | 1.819 | 0.706 |

**Five of six agree to ≤4.4%**, reproducing not just the level but the
tracer-to-tracer *variation* (LRG ~1.45, ELG2/QSO ~1.2) that defeated every
physical hypothesis tried.

Mechanism: the particle sum sees the true small-scale density; the mesh smooths
over 10 Mpc/h cells, which lowers `sum n_D n_R` wherever the selection function
is patchy below that scale (veto masks, fibre-collision holes, tile boundaries).
Suppression therefore varies per tracer — correlated with completeness without
equalling it (LRG 0.686-0.709 vs comp 0.693; but ELG2 0.809 vs comp 0.352).

### Hypotheses killed on the way (do not re-run these)

1. **n_eff definition.** FKP-consistent `A/S` gives 0.702 vs V_eff-match's 0.712.
   Identical. The functional was never the problem.
2. **Density dispersion at fixed z.** Needs implausible lognormal sigma = 1.26-1.85
   for BGS/LRG, and is *unreachable in the wrong direction* for LRG3/ELG2/QSO —
   adding scatter LOWERS P_shot (QSO 1.00 -> 0.23), because the FKP weight peaks
   at nbar*P ~ 1 and down-weights both ends. This is also why LRG3's CV(n) = 0.568
   still yields P_shot/uniform = 0.998.
3. **Weight dispersion.** Real and large (CV(w) = 0.31-0.61, measured), and it
   closes most of the *mean* offset (1.40 -> 1.08 residual) — but not the
   per-tracer pattern, and it over-shoots ELG2 (measured 1.45 vs required 1.22).
   A genuine survey property, but not the cause here.

### Consequence for the emulator

A splits as `A(N) = [patchiness] x integral(nbar^2 w^2 dV)`. The bracket is a
property of the MASK and RANDOMS — the same class as a randoms-derived window,
which policy permits (geometry, not clustering) — and to first order it is
N-independent, since n_D and n_R both scale linearly and the smoothing ratio
depends on the shape of the selection function, not its amplitude. Residual
N-dependence enters only weakly through `w_fkp = 1/(1+nbar*P)`, already modelled.
**So the N-scaling stays analytic and the DR1 value only calibrates geometry.**
This is NOT a fudge factor: it is a measured geometric normalization, not a
tuned parameter, and it does not absorb any cosmology or N dependence.

### Still open

**BGS residual 0.706** — an extra factor 1.42 beyond the norm ratio, unique to
BGS. Bright-time sample with its own footprint; suspicion is our V_survey/area
for that bin rather than the norm, but that is a guess and needs its own check.

Other facts from §10 worth keeping: DESI uses **all 18 randoms** ("more than 100x
the data density"), and per-tracer box sizes 4000/7000/9000/10000 Mpc/h for
BGS/LRG/ELG/QSO with 6 Mpc/h cells (k_Nyq ~ 0.5). The **10 Mpc/h norm cell is
separate** from the 6 Mpc/h measurement grid.

## §47 — DESI's norm reproduced from randoms alone: the normalization is GEOMETRY

§46 identified the mesh normalization as the cause but left it as a measured
ratio `A_naive/A_DESI`, which is a fudge factor by policy and — worse — a fixed
constant cannot respond to N_tracers. This section removes both objections.

### Reproducing Eq. (10.5) directly

Painted the DR1 v1.5 catalogues onto the 10 Mpc/h grid Eq. (10.5) specifies,
NGC+SGC, LRG 0.6–0.8, and evaluated two forms:

```
A_exact = (alpha_R/dV)   sum_cells n_D,i n_R,i      data x randoms
A_ran   = (alpha_R^2/dV) sum_cells n_R,i^2          randoms only (n_D ~ alpha_R n_R)
```

| NRAN | A_exact | A_ran raw | A_ran corr | corr/exact | exact/TRUTH |
|---|---|---|---|---|---|
| 4 | 9.03945 | 10.75558 | 9.04164 | **1.0002** | 1.0156 |
| 8 | 9.04465 | 9.89866 | 9.04158 | **0.9997** | 1.0162 |

Three results:

1. **Eq. (10.5) reproduces the bundle norm to 1.6%** (8.900322). The offset is
   stable across NRAN, so it is not statistical — almost certainly NGP vs DESI's
   TSC painting. Accept for now; revisit if 1.6% ever matters.
2. **Randoms-only equals data×randoms to 0.03%** once self-pairs are removed.
   `n_R,i^2 = sum_j w_j^2 + sum_{j!=k} w_j w_k`; the first term is pure shot
   noise, so the unbiased estimator is `sum_i n_R,i^2 - sum_all w_r^2`.
3. **The correction removes the NRAN dependence exactly**, not approximately:
   raw drifts 10.756 -> 9.899 while corrected moves 9.04164 -> 9.04158 (7e-6).

So the normalization is **pure survey geometry** — no data catalogue, no fitted
factor, computable from the random catalogues alone. That is the same footing as
a randoms-derived window, which policy permits.

### ⚠️ Why a single constant is NOT enough

`w_r = WEIGHT x WEIGHT_FKP` and `w_fkp = 1/(1 + nbar*P0)` depends on nbar —
which is exactly what N_tracers changes. Extracting one `G` at DR1 density would
silently freeze the FKP weighting and break the N-scaling, i.e. reintroduce the
§42 failure mode (a constant bias cancels between two N values; an N-dependent
one does not).

A 10 Mpc/h cell spans a narrow z range, so `w_fkp` is constant within a cell:

```
n_R,i        = w_fkp(z_i) * m_i          m_i = sum_j w_comp,j   (completeness only)
sum n_R,i^2  = sum_i w_fkp(z_i)^2 m_i^2
```

The extraction must therefore be a **per-z-slice geometry summary** — `sum m_i^2`,
`sum m_i`, cell count, and the self-pair `sum w_comp^2`, on the same z slices as
`~/data/desi/nz_slices/{tracer}_nz_slices.csv`. Then `A(N)` is analytic: reweight
each slice by `w_fkp(z; nbar(N))^2` and sum.

### Where this leaves the shot noise

Both halves of `P_shot = S/A` now come from DESI's own definitions:
- `S` verified to 42 ppm (§46)
- `A` verified to 1.6%, from geometry, with analytic N-dependence

No fitted parameter anywhere, and nothing that absorbs cosmology or N.

### Method notes

- Distance integrator (flat LCDM, Om = 0.31519 from AbacusSummit c000 incl. one
  0.06 eV neutrino) agrees with cosmoprimo to 0.007% over z = 0.6–0.8.
- `np.bincount` on flattened cell indices, not `np.add.at` — the latter is far
  slower at ~90M points.
- Grid from the data bounding box + 200 Mpc/h padding: 28.3M cells (NGC),
  15.8M (SGC) at 10 Mpc/h.
- Both A forms are invariant to NRAN in the mean (`n_R ~ N_ran`,
  `alpha_R ~ 1/N_ran`); only the Poisson bias in `sum n_R^2` is not, hence the
  self-pair subtraction rather than simply using all 18.

## §48 — the per-slice factorization works; the factor 2 was our w_fkp, and it exposes an n(z) discrepancy

### The factorization is sound (11%, not 2x)

Computing both forms in ONE script on ONE grid with ONE z-cut (LRG 0.6–0.8,
NRAN=2) removes the confounds that made the first comparison unreadable:

```
Q_exact = sum_i n_R,i^2 - sum_j (w w_fkp)^2                    = 1.52389e6
Q_recon = sum_s <w_fkp>_s^2 (sum_i m_i^2 - sum_j w_j^2)        = 1.69348e6
ratio 1.1113   (NGC 1.1215, SGC 1.0880)
```

`Q_exact` reproduces the direct mesh run (1.525e6), so §47's method is confirmed.
The per-slice reconstruction is good to **11%** — a real approximation error from
`w_fkp` varying within a slice, reducible with finer z bins, and worth reducing
since it is large next to §47's 1.6% painting offset.

### 🔴 The factor 2.096 was a self-inflicted error

The earlier reconstruction used `w_fkp` computed from **our** n(z) slices
(0.272–0.297). DESI ships it as a column, and their value is **0.19–0.21**:

```
(0.29/0.20)^2 = 2.10        observed discrepancy 2.096
```

Exactly the factor. Do not recompute a quantity DESI ships — `WEIGHT_FKP` is in
every clustering catalogue.

### 🔴 What that exposes: our n(z) is ~29% LOW

DESI's `NX` for LRG 0.6–0.8 is **3.47–3.98e-4** (`NX*P0 ~ 3.2`); ours is
**2.66–3.01e-4** (`nbar*P0 ~ 2.45`). Since `sum n_i V_i = N` holds exactly by
construction (§46), an n̄ that is 29% low means the slice **volumes are 29% too
large** — i.e. the effective area is nearer **5800 deg²** than the nominal 7500
(`V = N/nbar = 2.14e9` vs our `V_survey = 2.775e9`).

The nominal DR1 footprint is not the completeness-weighted effective area, and we
have been using the nominal one everywhere.

Worse, `~/data/desi/nz_slices/{tracer}_nz_slices.csv` carries **three** different
n̄ columns and none matches DESI:

| quantity | LRG2 |
|---|---|
| `nbar_design_file_volume` | 2.2e-4 |
| what `load_nz_slices` returns | 2.8e-4 |
| `nbar_file` = `nbar_shape_file_volume` | 5.3e-4 |
| **DESI `NX`** | **3.6e-4** |

And `file_area_deg2` is 30092.214 on row 0 but 20061.476 on rows 1+, with
`file_effective_area_deg2` 28651 / 19101. Neither is a plausible DESI area and it
should not vary by row. Row 0 also has `Nbin_file != shape_weight` while later
rows have them identical — consistent with the parser artifact §28 called
"harmless". It may not be.

### Why this matters beyond the norm

`V_survey` sets the covariance mode count, not just the shot noise. A 29% volume
error propagates into every sigma. This is also the leading candidate for the
**BGS residual** (§46, 0.706, needing an extra 1.42) — bright-time BGS would have
its own effective area, different again from the dark-time tracers.

### Open

1. Extract `<NX>(z)` per tracer from the catalogues (cheap — data files only) and
   compare against all three of our columns, for all six tracers.
2. Settle which of our n̄ columns is meant to be DESI's, and whether the
   `file_area_deg2` inconsistency is a parser bug or a misread of the source.
3. Only then implement §46/§47 — the norm fix depends on n̄ through `w_fkp`, so
   fixing the norm against a wrong n(z) would bake the error in.

## §49 — the FKP pivots in tracers.yaml are the wrong QUANTITY; §48's n(z) claim is NOT established

### Solid: our `fkp_p0` values are not DESI's FKP pivots

DESI 2024 II Eqs. (8.3)–(8.4), verbatim:

```
n_x(z, n_tile) = n(z) <C_assign>(n_tile)
w_FKP(z, n_tile) = 1 / [1 + n_x(z, n_tile) P0]
```

> "The value of P0 is chosen separately for each tracer, given an approximate
> nominal value of the power spectrum monopole P0(k = 0.15 h/Mpc). The values used
> in the DR1 analysis are P0,BGS = 7000, P0,LRG = 10,000, P0,ELG = 4000 and
> P0,QSO = 6000 (Mpc/h)^3. **These values are only roughly consistent with the
> actual clustering amplitude** of the respective DESI samples..."

So the pivots are a **convention**, coarse round numbers per tracer. Our
`tracers.yaml` carries DESI 2024 III **Table 2's P0(k=0.14)** — a *measured*
clustering amplitude, a different quantity:

| bin | ours (Table 2) | DESI Eq. (8.4) | ratio |
|---|---|---|---|
| BGS | 9200 | 7000 | 1.31 |
| LRG1 | 8900 | 10000 | 0.89 |
| LRG2 | 8900 | 10000 | 0.89 |
| LRG3 | 8400 | 10000 | 0.84 |
| ELG2 | 2900 | 4000 | 0.73 |
| QSO | 5000 | 6000 | 0.83 |

Wrong in both directions, by up to 31%. Confirmed empirically: back-solving
`P0 = (1/w_FKP - 1)/NX` on the LRG catalogue gives **10648 ± 17** (0.16% scatter)
against the stated 10000 — the 6.5% is Jensen bias from averaging `1/(1+nP)`
over a slice. The relation and the value both check out.

`NX` is DESI's own column: the local expected density `n(z)<C_assign>`, per
object. Do not recompute it (§48) — and note it is **not purely radial**, since
`<C_assign>` varies with n_tile.

### ⚠️ But applying the correct pivots makes z_eff WORSE

z_eff vs DESI's published values (2411.12021 Table 1), mean |error| over six bins:

| pivots | nbar scale | max |err| | mean |err| |
|---|---|---|---|
| Table-2 (current) | 1.00 | **0.650%** | **0.313%** |
| Table-2 | 1.29 | 0.945% | 0.457% |
| Eq-8.4 | 1.00 | 1.022% | 0.401% |
| Eq-8.4 | 1.29 | 1.311% | 0.545% |

The current configuration is the best of the four. Monotonic degradation in both
directions.

### 🔴 RETRACTION: §48's "our n(z) is ~29% LOW" is NOT established

§48 compared our slice n̄ (a **volume average**, `N x slice_fraction / V_slice`)
against `<NX>` averaged over **randoms weighted by WEIGHT** — an object-weighted
average of a spatially varying quantity. Those estimate different things, and a
22% gap between them is unremarkable. The comparison was set up wrong.

This also explains why the pivot fix alone degrades z_eff: only the product
`nbar*P0` enters `w_FKP`, so one side cannot be corrected while the other is
measured on a different footing.

### Do not change tracers.yaml yet

The pivot mismatch is real, but the one thing we can validate (z_eff against
published values) gets worse when we "fix" it. That is the signature of
compensating errors, and changing one of them alone is how you make a pipeline
agree with nothing.

Next, and it is a measurement not an inference: extract `<NX>` **volume-weighted**
on the same 10 Mpc/h mesh (cell-average NX, then average over cells, not over
objects). That is apples-to-apples with our slice n̄ and settles whether any
discrepancy exists. Only then revisit the pivots — together with n̄, not alone.

## §50 — the n(z) gap is REAL and converged at ~23%; §49's retraction was half right

Volume-weighted `<NX>` on the 10 Mpc/h mesh, LRG 0.6–0.8, NRAN 2/4/8.

### The estimator mattered, but only for 42% of it

| | ratio to our slice n̄ |
|---|---|
| `<NX>_obj` (object-weighted — what §48 used) | **1.394** |
| `<NX>_vol` (volume-weighted — correct) | **1.227** |

§49 retracted §48's "n(z) is ~29% low" on the grounds that the comparison was
object- vs volume-weighted. That was **half right**: switching estimators moves
1.394 → 1.227, closing 42% of the gap. The remaining **23% is real.**

`<NX>_obj` converges instantly (4.0083/4.0086/4.0084e-4 at z=0.60 across
NRAN 2/4/8) since object-weighting is occupancy-independent. `<NX>_vol` drifts
~0.6% per doubling and is still settling.

### The boundary systematic cancels in the ratio

Occupied-cell volume is badly behaved — 1.162 → 1.272 → 1.318 of our full-shell
volume across NRAN 2/4/8, **not converged**, because a 10 Mpc/h cell straddling
the patchy DESI mask counts as fully occupied and each extra random file finds
more edge cells. So `V_occ` is unusable on its own, and so is `int(NX dV)`
(1.453 → 1.572 → 1.619 × N).

But their **ratio converges**: boundary-corrected `int(NX dV)/N` = 1.250 →
1.235 → **1.229**, and it agrees with `<NX>_vol/ours` = 1.227 measured
independently. Two routes, same answer.

### What 1.23 means

`integral(NX dV) = 1.23 N` over our 7500 deg² shell. Either DESI's `NX`
overcounts by 23%, or **our V is 23% too large — an effective area near
6100 deg² rather than the nominal 7500.** The nominal DR1 footprint is not the
completeness-weighted effective area, and `V_survey` sets the covariance mode
count, not just the shot noise.

Still the leading candidate for the **BGS residual** (§46, 0.706): bright-time BGS
would have its own effective area again.

### Status of the three coupled quantities

- `fkp_p0`: wrong quantity, established (§49). DESI Eq. (8.4) pivots are
  7000/10000/4000/6000.
- n̄: ~23% low, established here.
- z_eff: currently agrees with DESI to 0.31% mean **with both errors in place**.

Only the product `nbar*P0` enters `w_FKP`, and z_eff degrades when either is
fixed alone (§49). With n̄ ×1.23 and the Eq-8.4 pivots, LRG2 gives
`nbar*P0 = 2.8e-4 × 1.23 × 10000 = 3.44` against DESI's measured `NX*P0 = 3.6` —
close, where the current config gives 2.49. **Fix them together and re-test
z_eff; do not fix either alone.**

## §51 — Eq. (2.1) reproduced from DESI's own randoms to 0.064%: a reference z_eff

Computing DESI 2024 III Eq. (2.1) directly from the v1.5 random catalogues —
`n_ran = sum(WEIGHT x WEIGHT_FKP)` per slice, weight `n_ran^2 r^2 dr`, mean z
within each slice from `sum(z w wf)/sum(w wf)`, dz = 0.01, NRAN = 2:

| bin | z_eff (DESI randoms) | published | err |
|---|---|---|---|
| BGS | 0.2954 | 0.295 | +0.138% |
| LRG1 | 0.5095 | 0.510 | −0.097% |
| LRG2 | 0.7058 | 0.706 | −0.028% |
| LRG3 | 0.9185 | 0.919 | −0.054% |
| ELG2 | 1.3169 | 1.317 | −0.010% |
| QSO | 1.4901 | 1.491 | −0.057% |

**mean 0.064%, max 0.138%** — against our pipeline's **0.313% / 0.650%**. Five
times better, with a residual consistent with the binning and NRAN=2 noise.

No n(z) model, no `fkp_p0`, no slice files, no effective-area assumption (the
area cancels in the ratio). Only DESI's catalogue and the fiducial distance
relation. This is a **reference implementation** of Eq. (2.1) and it validates
both the formula and the estimator.

### The missing ingredient, identified

`n_ran` uses **WEIGHT x WEIGHT_FKP**. `WEIGHT` carries completeness, imaging
systematics and redshift failures (DESI 2024 II Eq. 8.2). Our
`_desi_z_eff_from_nz` uses `nbar/(1 + nbar*P0)` — the FKP factor **only**.

That is the compensating error §49 was circling: with the completeness term
absent, the Table-2 pivots partially stand in for it, which is why "fixing" the
pivots alone made z_eff worse.

### It factorizes, so N-scaling stays analytic

```
n_ran,s = S1_s * w_fkp(z_s ; nbar(N))        S1_s = sum WEIGHT per slice
```

`S1_s` is randoms-derived geometry (already extracted, §47/§48) and every N and
cosmology dependence sits in `w_fkp` and `V_s(cosmo)`. So:

```
z_eff(N, cosmo) = SUM z_s [S1_s w_fkp,s]^2 / V_s   /   SUM [S1_s w_fkp,s]^2 / V_s
```

fully analytic, no fitted parameter, same footing as the §47 norm.

### Unblocks the §49/§50 tangle

We now have a target rather than a coincidence to preserve. The three coupled
quantities can be fixed **together** and checked against 0.064%:

1. add the `WEIGHT` (completeness) term via `S1_s`,
2. restore the Eq. (8.4) pivots (7000/10000/4000/6000) — note these are exactly
   what `_FKP_P0_BY_TYPE` held before commit 740402d, which replaced them with
   Table-2's `P0(k=0.14)`; `bao/fkp_analytic_cov.py:51` still has the correct
   `P_FKP_DEFAULT = 1.0e4`, so the two paths currently disagree for LRG,
3. re-examine n̄ (§50) once 1 and 2 are in.

If our z_eff does not approach 0.064% with all three, something else is wrong —
which is a far better test than any we have had.

## §52 — what DESI's `WEIGHT` column actually is (2411.12020, verified)

Needed before implementing §51, since `S1_s = sum WEIGHT` is the geometry term.

| symbol | definition | ref |
|---|---|---|
| `f_TLID` | inverse of the number of unique DESI targets competing for that tile+fiber | §5.1 |
| `w_comp = 1/f_TLID` | fiber-assignment completeness; "analogous to the SDSS close pair weight" | Eq. (5.2) |
| `f_tile` | per-`t_group` completeness for what `f_TLID` misses (fiber lost to a standard star/sky; ELG losing to an LRG). Analogous to SDSS sectors / `C_BOSS` | §5.1 |
| `w_zfail` | redshift-failure weight | §7 |
| `w_imsys` | imaging-systematics weight | §6 |
| `w'_tot = w_comp w_zfail w_imsys` | | Eq. (8.1) |
| **`w_tot = w'_tot / <w_comp>(n_tile)`** | **= the `WEIGHT` column** | Eq. (8.2) |

### Three consequences

1. **`WEIGHT` is NOT `1/completeness`.** Eq. (8.2) divides the mean completeness
   at each `n_tile` back out, so total data counts "sum to approximately the
   number of observed objects" while still tracking selection variation. What
   remains is the *variation about* the mean, not the mean. Consistent with §46:
   our per-bin counts match `N_dr1` **exactly**, rather than exceeding it.
2. **`f_tile` is applied to the RANDOMS, not the data** (§5.3, §8.1). So the data
   and random `WEIGHT` columns are different quantities — relevant because
   `S1_s` was extracted from randoms.
3. **Random weights are sampled FROM galaxies** (§8.1): randoms take redshifts
   and all weights "from randomly chosen galaxies", present "purely to make sure
   that their weighted (normalized) redshift distribution matches the data."

Point 3 explains §51's shape agreement: our `slice_fraction` matched the `S1`
shape to **0.77%** because the randoms' radial distribution is shuffled *from*
the data and must match by construction. It also confirms `S1_s` is a
**geometric** quantity — mask, tiling, per-region normalization — not an
independent re-measurement of n(z). That is the footing policy allows.

### ⚠️ Caveat for implementation

§5.3 states the fiducial `w_comp` "does not produce unbiased 2-point clustering
statistics" alone — the **θ-cut** removes the small-angle bias and is the DR1
default. Our pipeline has no θ-cut. Adopting DESI's weighting therefore matches
their *weights* but not their *pair cut*; say so explicitly rather than implying
full equivalence.

## §53 — z_eff computed DESI's way: 0.313% -> 0.062%

Three coupled corrections, landed together because each alone makes things worse
(§49). Benchmarked by `shapefit/benchmark_desi.py`.

### 1. Eq. (2.1) now uses the WEIGHTED RANDOM density

`n_ran,s = S1_s * w_fkp(z_s ; nx_s)`, so the Eq. (2.1) weight is
`(S1_s w_fkp)^2 / V_s`, with both inputs from DESI's own v1.5 randoms:

- `S1_s` = `sum WEIGHT` per slice — mask, tiling, per-region normalization.
  Survey GEOMETRY, fixed in N.
- `nx_s` = `NX` = `n(z) <C_assign>` (2411.12020 Eq. 8.3) — the density DESI's
  own `WEIGHT_FKP` is built from. SCALES with N.

Was `nbar_file`, which is neither (1.19-2.37x high per tracer). Shipped as
`~/data/desi/nz_slices/{tracer}_desi_nx.csv`; falls back with a warning where
absent (LRG3_ELG1, which needs the LRG+ELG_LOPnotqso catalogue).

### 2. FKP pivots restored to Eq. (8.4)

7000 / 10000 / 4000 / 6000. These are exactly what `_FKP_P0_BY_TYPE` held before
commit 740402d replaced them with Table-2's `P0(k=0.14)` — a measured clustering
amplitude, not the convention DESI weights with.

### 3. Footprint is PER TRACER (§54 below)

### Result

| | mean \|err\| | max \|err\| |
|---|---|---|
| before | 0.313% | 0.653% |
| **after** | **0.062%** | **0.121%** |
| reference (Eq. 2.1 on DESI's randoms, §51) | 0.064% | 0.138% |

At the reference. QSO −0.476% → −0.054%, LRG3 +0.370% → −0.055%, ELG2 +0.653%
→ −0.013%.

**N-dependence preserved and stronger**: LRG3 +2.10% across [0.5, 1.5] x N_dr1
(§42 measured +1.22%), ELG2 +0.99%, same sign pattern and ordering. N enters
only through `w_fkp = 1/(1 + nx*alpha(N)*P0)` — `S1` is geometry and a uniform
factor would cancel in a weighted mean regardless.

## §54 — the footprint is per TRACER, not per release

DESI 2024 II Table 2 gives area per tracer class, because priority vetoes remove
sky from lower-priority samples ("a QSO target can remove sky area from lower
priority samples") and imaging vetoes differ:

| | BGS | LRG | ELG | QSO |
|---|---|---|---|---|
| area [deg²] | 7473 | 5740 | 5924 | 7249 |
| ours was | 7500 | 7500 | 7500 | 7500 |
| n̄ correction | 1.004 | **1.307** | **1.266** | 1.035 |

Now `area_deg2` in tracers.yaml, read via `util.tracer_area()`.

**This is why BGS was the outlier in §46, §50 and §51**: BGS (0.996) and QSO
(0.967) barely move, so they never carried the error LRG (0.765) and ELG (0.790)
did. Three "anomalies" and one cause.

Validated against DESI's own `NX` — our `n_eff` over their FKP²-weighted ⟨NX⟩:

| | BGS | LRG1 | LRG2 | LRG3 | ELG2 | QSO | mean | scatter |
|---|---|---|---|---|---|---|---|---|
| before | 0.998 | 0.758 | 0.735 | 0.466 | 0.631 | 0.972 | 0.760 | 24.3% |
| after | 1.001 | 0.991 | 0.961 | 0.629 | 0.802 | 1.010 | **0.899** | **15.5%** |

Confirms §50's n(z) gap was the footprint. LRG3 (0.629) remains open — its n(z)
falls steeply across 0.8–1.1, so the FKP-weighted mean is sensitive to shape.

⚠️ Area is GEOMETRY and is held fixed. `N_tracers` is the design variable and
scales the DENSITY within the footprint; scaling area with N instead would leave
n̄ invariant and the design axis inert. Caveat: the areas are coupled across
tracers by the priority ordering, so a design that changed observing priorities
would move them, and the pipeline would not know.

### What did NOT improve, and why that is expected

`--check shot` ratios move 0.699 -> 0.535 (LRG2). That compares `1/n_eff` to
DESI's `S/A` with `A` the mesh norm we have NOT implemented (§46/§47). We have
corrected the density while the normalization is still ours, so the comparison
is mismatched in a new way. Not a regression: §46 already established the
shot-noise gap is the norm, not n̄.

### Still open

- The mesh norm in the covariance path (§46/§47).
- `fkp_analytic_cov.py:51` `P_FKP_DEFAULT = 1.0e4` is still uniform across
  tracers where Eq. (8.4) wants 7000/4000/6000 for BGS/ELG/QSO.
- The covariance still uses a THIRD n(z) (`load_nz_slices`, N*frac/V) — now
  improved by the area fix but not yet routed through `NX`.
- LRG3's residual density ratio, 0.629.

### Regeneration

z_eff is a per-sample emulator input (§42), so this invalidates the goldens and
BOTH v2 training sets. Do the remaining items above before regenerating, so the
cost is paid once.

## §55 — the FKP pivot and footprint were also uniform in the CONFIG-SPACE path

> ⚠️ **The covariance ratios below are Kaiser-era and will not reproduce on
> HEAD.** `--check cov` ran Kaiser unconditionally until the §96 fix, and
> §85/§87 later changed n(z). Both moved these numbers. See §96 for the
> current table and for why the two causes must not be conflated.

§53/§54 fixed the z_eff and shapefit paths. The production **BAO config-space**
path — `XiSigmaGenerator`, the emulator's σ-triplet driver — carried the same
two errors independently:

| | was | now |
|---|---|---|
| `_AREA` (config_space.py:56) | 7500 for every tracer | `util.tracer_area(tracer)` |
| `P_FKP` | `P_FKP_DEFAULT = 1.0e4` for every tracer | `_pivot(tracer)` from tracers.yaml |

`P_FKP_DEFAULT = 1e4` is **LRG's** Eq. (8.4) value, applied to all six. Wrong by
1.43x for BGS (7000), 2.5x for ELG (4000) and 1.67x for QSO (6000).

Threaded at four sites: `load_nz_slices` and both `gaussian_xi_multipole_cov`
calls in the bundle builder, plus `XiSigmaGenerator.windowed_cov` — the last of
which feeds production emulator training data, so it mattered most.

`_AREA` survives as a fallback for call sites with no tracer in hand, documented
as such. The synthetic self-test at config_space.py:479 keeps the default
deliberately: it uses a uniform one-slice n(z) with no tracer.

⚠️ This changes the production BAO covariance, and therefore every BAO σ. The
bao goldens must be regenerated and the change measured before the config-space
training data is trusted. Not yet done.

### Consistency check that motivated the area fix

`integral(NX dV)` against `N_tracers`, with DESI's density over DESI's footprint:

| | BGS | LRG1 | LRG2 | LRG3 | ELG2 | QSO |
|---|---|---|---|---|---|---|
| Table-2 areas | 1.014 | 1.003 | 1.020 | 1.017 | **1.173** | 1.003 |
| uniform 7500 | 1.018 | 1.310 | 1.333 | 1.329 | 1.485 | 1.038 |

Five of six within 2%. A triangular check between three independently sourced
quantities — DESI's measured `NX`, DESI's Table 2 area, and our
`targets x comp x efficiency` — so agreement at 2% is meaningful.

**ELG2 (1.173) is now the open one.** Its `analyses` split (ELG1 vs ELG2 within
the 0.8–1.6 catalogue) is the obvious suspect; Table 2's area and counts cover
the full ELG range while our bin is 1.1–1.6 only.

### Still open after this

- The **mesh norm** (§46/§47): validated to 0.03% from randoms alone, still not
  wired into the covariance. Until it is, `--check shot` compares `1/n_eff`
  against DESI's `S/A` and is not a fair test.
- The covariance's **third n(z)**: `load_nz_slices` still builds `N*frac/V`
  rather than using `NX` directly. The area fix moved it from 0.760 to 0.899 of
  DESI's density; routing through `NX` would close the rest.
- **LRG3's 0.629.** Note this compares `n_eff` (a V_eff-matched effective
  density from the Brent solve) against an FKP²-weighted mean of `NX`. For a
  steeply falling n(z) — which LRG3 has across 0.8–1.1 — those are not the same
  functional, so part of the gap may be the comparison rather than the pipeline.

## §56 — §45 overstated: the "floor violation" rests on two untested assumptions

§45 concluded that DESI's covariance "sits below the cosmic-variance floor",
treating that as a hard physical impossibility on their side. That claim is
stronger than the evidence supports, and the balance of evidence now points the
other way.

### The evidence against §45's framing

**DESI's covariance is externally validated; our floor is not.** §45's own chain
showed that our Fisher, using DESI's covariance, reproduces their published σ to
0.56–0.86 — a normal Fisher-at-truth vs MCMC-posterior gap. So their covariance
is self-consistent with constraints that appear in a published paper. Meanwhile
the "floor" is a formula we wrote down. When an externally validated measurement
and an in-house bound disagree, the bound is the more likely suspect.

### The two assumptions

1. **That the shipped covariance carries the same normalization as the shipped
   data vector.** §46 verified the *data vector* is in normalized units (bundle
   P0 / plain P0 = 0.92–1.07 where raw units would demand 0.07–0.14). It never
   verified the *covariance*. The files carry no normalization metadata at all —
   no attributes, just `value` and an observable grid labelled
   `mesh2_spectrum_poles`. §45's own finding that the discrepancy is **flat in
   k** is exactly a normalization signature.

2. **That `N_modes = V k²Δk / 2π²` bounds a cutsky FKP estimator.** That is the
   periodic-box mode count. DESI measures on a padded FFT box (7000 Mpc/h for
   LRG, §10) with FKP weights and a survey window; the mapping from box modes to
   independent modes for a weighted, windowed, cutsky estimator is not that
   formula. §45 applied a textbook periodic-box bound to a measurement it does
   not obviously govern.

### Corrected reading

The covariance ratios (ours 2.28–3.62 × DESI's, §55-era numbers) are **not**
evidence that DESI's covariance is wrong. They are evidence that
**our comparison of covariances rests on an unverified normalization and an
unjustified mode count.** Nothing about the ratio has ever been interpretable,
which is consistent with the fact that no correction has ever moved it: not the
window treatment (§44), the shot noise (§46), the mesh norm (§55, tested — moves
it the wrong way by 1.88x), n(z), the footprint, or the pivots.

### Consequence

The covariance ratio should not be used as a target, and the quarantine §45
imposed stands — but for a different and weaker reason than §45 gave. The
element-level comparison is unusable until (1) is settled, which needs
either normalization metadata we do not have or an independent handle on the
mock covariance's units.

**`--check compressed` remains the usable end-to-end test**, and note it uses
OUR covariance (`our_forecast` with no `cov_override`) against DESI's published
constraints — not DESI's covariance. It is the only comparison here that has
never depended on the disputed normalization.


## §57 — Projection effects do NOT explain the `m` correlation deficit (`mcmc.py`)

> **PARTLY SUPERSEDED by §63.** This section runs one tracer (LRG2), one seed,
> 780 iterations. The 6-tracer × 4-seed × 2500-iteration sweep reverses two of
> its three `m`-correlation results *on LRG2 itself*: ρ(qiso,m) 0.52 → **0.70**
> (here: 0.28) and ρ(qap,m) 0.27 → **0.26** (here: −0.63). The σ results below
> hold 6/6. Read §63 for the numbers; this section for the reasoning that
> motivated the test.

§45–§56 left one open discrepancy that no covariance-level fix has touched:
against DESI's published 4×4, **every ρ involving `m` is under-predicted**
(mean |ρ| ratio 0.356) while **every ρ not involving `m` is over-predicted**
(1.399) — and σ(m) itself is the best-matching of the four σ. Three
explanations were checked and eliminated before this section:

1. the velocileptors swap — already done (§22), we run REPT in production;
2. counterterm prior widths — ours are DESI's N(0, 12.5) exactly (2411.12021);
3. a free `dn` — already fixed, as DESI fix it.

That left **projection effects**. Our targets come from a Fisher matrix, the
Gaussian approximation of the likelihood *at the peak*. DESI's published 4×4
(2411.12021 App. A) is a Gaussian *fit to an MCMC marginal posterior*, and DESI
name both mechanisms that make those different objects (§4.5): the **prior
weight effect** and the **prior volume effect**, the latter explicitly able to
"shift the peak of the marginal posterior away from the most-likely value". A
Fisher matrix can produce neither. If the `m` row is where our likelihood is
most non-Gaussian, marginalisation was the obvious candidate.

### The test

`shapefit/mcmc.py` — emcee over the *same* likelihood and the *same* priors the
Fisher linearises (priors read off the parameter objects, so the comparison
measures the Gaussian approximation and not a prior change), compressed through
the same reduction as `_sf_fisher_reduction`: `f_sigmar = df·f_sigmar_fid`,
`m = dm` (§35), unit Jacobian.

LRG2, REPT, 32 walkers × 780 iterations, 40% burn-in, acceptance 0.24, ~1.8 h.

```
                       Fisher      MCMC      DESI     F/D     M/D
sigma_qiso             0.0150    0.0179    0.0168   0.893   1.067
sigma_qap              0.0497    0.0559    0.0529   0.939   1.056
sigma_f_sigmar_frac    0.1073    0.1078    0.1096   0.979   0.983
sigma_m                0.0668    0.0568    0.0690   0.968   0.823
rho_qiso_qap           0.2789    0.3484    0.2390   1.167   1.458
rho_qiso_f_sigmar      0.0568   -0.1675   -0.0129  -4.390  12.934
rho_qiso_m            -0.1705   -0.0930   -0.3296   0.517   0.282
rho_qap_f_sigmar      -0.6901   -0.7712   -0.5425   1.272   1.422
rho_qap_m             -0.0536    0.1251   -0.2003   0.267  -0.625
rho_f_sigmar_m         0.0746   -0.0297    0.2423   0.308  -0.123
```

### Result: the fourth explanation is eliminated too

**The σ behave as projection effects predict.** Marginalising widens the
posterior relative to the peak curvature, and σ(qiso) and σ(qap) move from
under-predicting DESI to slightly over-predicting (0.893 → 1.067, 0.939 →
1.056); σ(fσ_r) was already right and stays right (0.979 → 0.983). That is the
expected signature, and it confirms the machinery works.

**The `m` row does the opposite.** σ(m) moves *away* from DESI (0.968 → 0.823),
and every ρ involving `m` gets *worse*, two of the three flipping sign:

  - ρ(qiso, m)   −0.171 → −0.093   vs DESI −0.330   (0.517 → 0.282)
  - ρ(qap, m)    −0.054 → **+0.125**  vs DESI −0.200   (0.267 → −0.625)
  - ρ(fσ_r, m)   +0.075 → **−0.030**  vs DESI +0.242   (0.308 → −0.123)

So marginalisation is not the missing ingredient. Whatever couples `m` to the
other three in DESI's posterior is absent from our likelihood *before*
projection, and projection moves us further from it, not closer.

`ρ(qiso, fσ_r)` is worth flagging separately: DESI's is ≈0 (−0.013), so the
ratio column is meaningless there (−4.39, 12.93 are division by near-zero, not
a 13× error). The absolute values are 0.057 → −0.168 against −0.013; small
numbers, but the MCMC does move it well past DESI's.

### Caveats

**One seed.** `feedback_mcmc_chain_noise_sparse_tracers` and the bao CHANGELOG
both record that per-seed scatter is what bites, worst for the sparse tracers.
No seed sweep has been run, so the third decimal of every MCMC number above is
untrusted. The *sign flips* in ρ(qap, m) and ρ(fσ_r, m) are large enough that
seed noise is unlikely to be the whole story, but that has not been shown.

**One tracer.** LRG2 only, because the run is ~1.8 h and the log-prob closure is
not picklable, so there is no multiprocessing pool yet.

### Status

The `m` correlation deficit is now the one substantive open discrepancy in the
shapefit validation, with four explanations eliminated: theory (§22), priors,
`dn`, and projection (here). It does not block the emulator — `m` is a target we
predict and σ(m) matches DESI to 0.968 under the production Fisher path — but it
means our 4×4's `m` row should not be treated as validated at the ρ level.


## §58 — the per-tracer footprint never reached the generators

§54 replaced the uniform 7500 deg² footprint with DESI 2024 II Table 2's
per-tracer areas (BGS 7473, LRG 5740, ELG 5924, QSO 7249). The fix went into
`core.build_shapefit_likelihood`, which resolves

```python
area = float(area) if area is not None else tracer_area(tracer_bin, dataset)
```

— a **fallback**, applied only when the caller passes nothing. Six call sites
were passing something: `dataset_area("dr1")` = 7500. They therefore overrode
the correction and went on running the old geometry.

### The split

| path | area used | affected |
|---|---|---|
| `our_forecast` (`--check compressed`, every comparison plot) | `tracer_area` | no |
| `mcmc.py` (§57 and the seed sweep) | `tracer_area` | no |
| `benchmark_desi.py` | `tracer_area` | no |
| **`generate_covar_data.py`** | 7500 | **yes** |
| **`generate_mean_data.py`** | 7500 | **yes** |
| **`regress_sigmas.py`** (`_AREA`) | 7500 | **yes** |
| `validate_forecast.py` (3 sites) | 7500 | yes |
| `compare_to_desi.py` (analytic-cov sites) | 7500 | yes |

So **the pipeline we validate was not the pipeline we generate training data
with**. Every number quoted against DESI in §54–§57 came from the corrected
path; every training label came from the uncorrected one.

### Cost, measured

Kaiser Fisher at the DESI fiducial and the DR1 count, area 7500 vs per-tracer,
everything else fixed:

```
LRG2   7500 -> 5740     sigma_qiso   -8.4%   sigma_qap   -8.7%
                        sigma_f_sr   -6.2%   sigma_m    -10.3%
ELG2   7500 -> 5924     sigma_qiso   -1.2%   sigma_qap   -1.9%
                        sigma_f_sr   -0.4%   sigma_m     -4.5%
QSO    7500 -> 7249     all four     <0.5%
```

**The sign is the one that matters and it is not the obvious one.** A bigger
area dilutes n̄ = N/V at fixed N, which raises shot noise — but it also buys
volume, and the volume wins. So the 7500 made the forecast *tighter*: the
emulator was being taught that DESI is **more** constraining than it is, by
6–10% on the three LRG bins, ~2–5% on ELG2, and negligibly on BGS/QSO.

That per-tracer pattern is the same one that ran through §46–§51, where BGS and
QSO kept behaving differently from LRG and ELG. Their areas were already nearly
right (0.996 and 0.967 of 7500); LRG's and ELG's were not.

### z_eff is untouched, and that is why this survived §53

Under `Z_EFF_CONVENTION = "desi_eq21"` the area **cancels** out of z_eff: the
per-slice weight carries `1/V_bin` and `V_bin ∝ area`, so it divides out of the
ratio. Measured z_eff is identical to eight decimals at either area. §53's
0.062% agreement was therefore never evidence that the footprint was right
anywhere — it could not have been.

### The consistency check was blind by construction

`validate_forecast.py`'s z_eff covar-vs-mean check carried this rationale:

> Note `area` is deliberately NOT passed to run_fisher [...] Forcing them equal
> here would hide a drift between those two routes to the footprint.

The intent is right and it did not work. The two routes *were* drifted — 5740
on the covar side, 7500 on the mean side, a factor 1.31 — and the check passed,
because the only quantity it compares is the one the area cancels out of. A
test that watches for drift in a variable its observable is independent of
cannot fail. Both sides now resolve `tracer_area`, and the docstring says
plainly that this is not a footprint test.

### Fix

All six call sites resolve `util.tracer_area(tracer, dataset)`; `--area` still
overrides. `regress_sigmas._AREA` became `_area(tracer)` — a per-tracer
footprint cannot be a module constant, and freezing one was the same mistake as
the bao golden pinning z_eff (commit 19dc4b3): a harness that freezes an input
stops testing the code that derives it.

### Consequence

The golden baseline must be regenerated, and both v2 training sets were already
invalidated by §53–§55 — this adds a reason and does not change that verdict.
**Regenerate with the fix in, or the regeneration inherits the bug.**

Nothing in §54–§57 is retracted: those numbers all came from `our_forecast` or
`mcmc.py`, both of which were already correct.


## §59 — shapefit mean eval was raising on every sample

`util.get_pipeline(analysis="shapefit", quantity="mean")` builds the ground
truth `eval.py` scores the mean emulator against. It called

```python
sf_fs._worker_run_mean_targets((sample, _tracer, _z, None))
```

with a **4-tuple**, against a worker whose task contract is **6 fields**:

```python
(sample, tracer_bin, z_eff, param_defaults, area_deg2, dataset) = args_tuple
```

Verified by calling it:

```
target_names: ['qiso', 'qap', 'f_sigmar', 'm']
CRASH: ValueError not enough values to unpack (expected 6, got 4)
```

So `eval.py --analysis shapefit --quantity mean` could not have scored a single
sample. And it failed in the worst available way: the unpack sits *above* the
worker's `try`, so instead of the `(None, None, traceback)` its contract
promises — which the caller checks for and turns into a clean RuntimeError —
it raised a bare `ValueError` out of the worker.

### How it drifted

The worker grew `area_deg2` and `dataset` when §42 made z_eff depend on the
sampled cosmology and on N_tracers. Every other caller was updated;
`get_pipeline` was not. The plan's step-8 round trip (`train.py` → `eval.py`
for `--quantity mean`) predates §42, so nothing re-exercised it afterwards.
This is the third instance of the same failure mode, after §30 ("changing a
default broke callers of the old one") and §58 — a shared contract changing
under a caller that no test covers.

### The second bug underneath it

The call also pinned `z_eff` to one fiducial value, computed once per tracer:

```python
z_eff = gen_mean._fiducial_z_eff(tracer_bin, sf_core.dataset_area("dr1"))
```

That is the pre-§42 convention. `generate_mean_data.py` passes `z_eff=None` so
the worker derives it *per sample*. Fixing only the arity would have produced a
silently wrong answer instead of a crash: eval would score the emulator against
labels evaluated at a different redshift from the ones it was trained on. The
crash was, in this one respect, lucky.

Its area argument was `dataset_area("dr1")` = 7500, the §58 bug again.

### Fix

Pass the full 6-tuple with `z_eff=None` (derive per sample, as the generator
does) and `tracer_area(tracer_bin, "dr1")`. The `generate_mean_data` module
load exists only for `_fiducial_z_eff` and is dropped.

Verified after the fix: `qiso = qap = 1` and `m = 0` at the DESI fiducial (the
identity §38–§41 pin), and all four move under `omega_cdm +5%`.


## §60 — §17's correction never reached `f_sigmar`

§17 established that DESI's σ must be divided by the **fiducial**, not by the
measured central value, because DR1's measurement sits up to 5–6% off its
fiducial and using it "inflated DESI's σ and so deflated every ratio". It fixed
`sigma_qiso` and `sigma_qap`. It left the third parameter on the measurement:

```python
"sigma_f_sigmar_frac": float(sig[2] / vec[2]),   # vec[2] = MEASURED f sigma_s8
```

Our side has always divided by our own fiducial (`compare_to_desi.py`,
`f_sigmar_fid`), so the comparison carried a tracer-dependent skew of
measured/fiducial — and here that factor is **larger** than the one §17 fixed,
because fσ8 is measured far less precisely than D_V/r_d:

| tracer | measured fσ8 | fiducial (Table 11) | meas/fid |
|---|---|---|---|
| BGS | 0.3772 | 0.4723 | **0.799** |
| LRG1 | 0.5136 | 0.4733 | 1.085 |
| LRG2 | 0.4836 | 0.4608 | 1.049 |
| LRG3 | 0.4222 | 0.4398 | 0.960 |
| ELG2 | 0.3767 | 0.3944 | 0.955 |
| QSO | 0.4349 | 0.3750 | **1.160** |

−20% to +16%, against 0.94–1.04 for q.

### Why the fiducial is the right denominator here too

Not merely by analogy with §17. Our mean pipeline returns **f_sigmar = 0.460725
at the LRG2 fiducial** against Table 11's **0.4608** — the same number to 0.02%.
So "our fiducial" and "DESI's fiducial" are not two conventions, they are one
quantity, and dividing each side by it compares σ against σ directly. It also
absorbs the small z_eff offset between the two sides in a controlled way, which
dividing by the measurement does not: that mixes the z offset with DR1's
fluctuation.

### Effect on the reported agreement

`--check compressed`, REPT, ours/DESI on the fσ_r column:

| tracer | before | after |
|---|---|---|
| BGS | 0.67 | **0.84** |
| LRG1 | 1.11 | 1.02 |
| LRG2 | 0.98 | 0.93 |
| LRG3 | 0.77 | 0.80 |
| ELG2 | 0.54 | 0.57 |
| QSO | 0.74 | **0.64** |

Mixed, not uniformly favourable: BGS improves sharply, QSO degrades sharply.
That is the expected signature of removing a data fluctuation rather than of
tuning. The six ρ are untouched — a ratio to a constant leaves ρ invariant,
verified (`rho_qiso_m` LRG2 = −0.329629 before and after).

Note the MCMC sweep's JSON files carry a `"desi"` block computed before this
change, so their printed `M/DESI` for f_sigmar is stale by the factors above.
The plots read `desi_reference` live and are correct.


## §61 — the pipeline's two n(z) definitions, and ELG2's 15%

With §58's per-tracer footprint in, the two independent n(z) the pipeline
carries can finally be compared without the area confounding them:

* the **covariance** builds `nbar_i = N_tracers × frac_i / V_i` — the design
  count over slice fractions over comoving shell volume. This is the one
  `N_tracers` acts on, so it is the design axis.
* **z_eff** uses DESI's `NX` column from their randoms (§51–§53),
  `n(z)⟨C_assign⟩`, the density their own `WEIGHT_FKP` is built from.

Nothing in the code forces these to agree. Per-slice ratio of the first to the
second, and the same statement as an implied galaxy count (∫NX dV over the
slices, against the count we feed in from `desi_data.csv`):

| tracer | per-slice mean | N (desi_data.csv) | N implied by NX | ratio |
|---|---|---|---|---|
| BGS | 1.003 | 3.000e5 | 3.042e5 | 0.986 |
| LRG1 | 0.997 | 5.069e5 | 5.082e5 | 0.997 |
| LRG2 | 0.980 | 7.719e5 | 7.876e5 | 0.980 |
| LRG3 | 0.979 | 8.598e5 | 8.749e5 | 0.983 |
| **ELG2** | **0.850** | **1.416e6** | **1.660e6** | **0.853** |
| QSO | 0.998 | 8.567e5 | 8.591e5 | 0.997 |

Five of six agree to within 2%. ELG2 is 15% low: DESI's randoms imply 1.66M
ELG2 galaxies in 1.1 < z < 1.6, and we feed the pipeline 1.416M.

This is the same discrepancy as the old `∫NX dV/N` check's 1.173 (= 1/0.853),
now isolated to one tracer because the footprint is no longer confounding it.

Two candidate causes are eliminated:

* **not fraction normalisation** — every tracer's `frac` sums to exactly 1.0000.
* **not an ELG1/ELG2 slice mixup** — ELG2's slices span 1.100–1.600, the right
  bin (§31/§32).

What remains is on the `desi_data.csv` side: whether that ELG2 count is after a
cut `NX` does not carry. That needs the catalogue, not more arithmetic.

**It does not explain ELG2's tight σ, and points the wrong way.** ELG2 is our
worst σ agreement (fσ_r 0.57, qap 0.59). Raising N to the randoms-implied 1.66M
raises n̄ by 17%, which *lowers* our σ and makes the ratio worse, not better.
Whatever is behind ELG2's tightness, this is not it.

### §61a — where ELG2's 1.416M comes from, and what it is not

`ntracers("ELG2", "dr1")` is a literal table lookup. ELG2 declares no
`components` in tracers.yaml, so `util.ntracers` falls through to the `passed`
column of `~/data/desi/bao_dr1/desi_data.csv`:

```
tracer,passed,observed,z,efficiency,...
ELG2,1415707.0,1947327.372764787,1.317,0.727,...
```

and `1947327 × 0.727 = 1415707` exactly — `passed = observed × efficiency`,
with 0.727 the ELG redshift-success rate (DESI 2024 II Table 2).

**The obvious hypothesis is wrong.** If DESI's `NX` came from randoms matched to
the successful-redshift catalogue, applying the efficiency again would
under-count. QSO refutes it: its efficiency is 0.668, *lower* than ELG's, and

```
tracer   passed     observed    eff     NX implied   NX/passed   NX/observed
BGS      3.000e5    3.034e5    0.989    3.042e5        0.986        0.997
LRG1     5.069e5    5.115e5    0.991    5.082e5        0.997        1.007
LRG2     7.719e5    7.789e5    0.991    7.876e5        0.980        0.989
LRG3     8.598e5    (components)   -    8.749e5        0.983          -
ELG2     1.416e6    1.947e6    0.727    1.660e6        0.853        1.173
QSO      8.567e5    1.282e6    0.668    8.591e5        0.997        1.493
```

QSO's `NX/passed = 0.997` and `NX/observed = 1.493`: the efficiency is applied
exactly once, correctly, at an efficiency as low as ELG's. So this is not a
convention error in the pipeline — it is specific to ELG2, which matches
*neither* column (0.853 of `passed`, 1.173 of `observed`).

**The live hypothesis: a z-independent efficiency on a z-dependent quantity.**
Inverting, DESI's randoms imply an effective ELG2 success of 1.660/1.947 =
**85.3%** against the 72.7% applied. And `desi_tracers.csv` gives ELG1 and ELG2
the *same* efficiency and completeness:

```
ELG1,ELG,0.727,0.352,...
ELG2,ELG,0.727,0.352,...
```

0.727 is the ELG **sample average**, applied uniformly to both bins. ELG
redshift success is strongly z-dependent ([OII] moving through the sky-line
forest), so a shared average necessarily under-counts one bin and over-counts
the other. An ELG2 true success near 85% with ELG1 correspondingly worse
reproduces the measurement exactly.

**Not tested, and not testable locally.** Confirming it needs `∫NX dV` over
ELG1's 0.8–1.1 range, and no `ELG1_desi_nx.csv` exists — only ELG2's. The ELG
randoms over that range would have to come from CFS (§43's recipe). Until then
this is a hypothesis with one supporting coincidence, not a result.

**Why it matters beyond a bookkeeping error.** `N_tracers` is the emulator's
design variable, and `ntracers_range` centres the training box on `passed`
(`low 0.5`, `high 1.5`). If ELG2's DR1 anchor is 15% low, the entire ELG2 design
box is centred on the wrong point — not just one evaluation. That is a
different and worse failure than a mis-scaled forecast.

### §61b — RETRACTION: the ELG2 count is DESI's own, the NX integral is the suspect

§61 and §61a put the ELG2 discrepancy on the `desi_data.csv` side — "whether
that ELG2 count is after a cut NX does not carry", and a hypothesis that 0.727
under-counts ELG2. Both are wrong. Our counts are DESI's published values:

| tracer | ours | DESI 2024 V Table 1 | rel |
|---|---|---|---|
| BGS | 300017 | 300017 | 0 |
| LRG1 | 506911 | 506905 | 1.2e-05 |
| LRG2 | 771894 | 771875 | 2.5e-05 |
| LRG3 | 859822 | 859824 | −2.3e-06 |
| **ELG2** | **1415707** | **1415687** | **1.4e-05** |
| QSO | 856652 | 856652 | 0 |

(also in DESI 2024 II Table 2). Every tracer agrees to ≤2.5e-5. `passed =
targets × comp × efficiency` reproduces the published counts exactly, ELG2
included — so the 0.727 shared-efficiency hypothesis in §61a is dead: if it
mis-split ELG1/ELG2, the ELG2 total would not land on DESI's number to 20
galaxies.

**The suspect is `∫NX dV`, which over-predicts by 17%.**

### The live hypothesis, with the ordering that supports it

`NX` is `n(z)⟨C_assign⟩` (2411.12020 Eq. 8.3) — already completeness-weighted —
and `{tracer}_desi_nx.csv` stores a **randoms-weighted mean** of it per slice.
Recovering N by `Σ NX_i V_i` over the geometric footprint is only exact when
⟨C_assign⟩ is uniform across that footprint. Sorted by assignment completeness:

| tracer | comp | NX-implied / N |
|---|---|---|
| QSO | 0.874 | 0.997 |
| LRG | 0.693 | 0.980–0.997 |
| BGS | 0.636 | 0.986 |
| **ELG** | **0.352** | **0.853** |

Monotonic. ELG's fibre assignment is both the lowest (35.2%, it is the lowest-
priority target class) and the most spatially variable, so the randoms-weighted
mean departs furthest from the volume average. The other five sit at 64–87% and
land within 2%.

### What this changes

* **The training input is not wrong.** `N_tracers` for ELG2 is DESI's published
  count, so the design box is centred correctly. §61a's closing claim — that the
  entire ELG2 box is miscentred — is **withdrawn**.
* **z_eff is what consumes NX**, and it is a ratio, so a uniform 17% scale error
  in NX largely cancels there. That is consistent with ELG2's z_eff agreeing
  with DESI's published value to 0.062% (§53) despite this.
* What remains open is whether the per-slice SHAPE of NX is also affected, which
  would not cancel in z_eff. Testing that needs the raw randoms, not the
  aggregated table.

**Nothing about ELG2's tight σ is explained by this**, and the §61 note stands:
the covariance's n̄ comes from `N_tracers × frac / V`, which uses the correct
count, not from NX.

### §61c — RESOLVED: there is no ELG2 bug; two different densities were being compared

The DR1 LSS clustering catalogues are on the **public** server, so this needed
no NERSC access at all (see the note at the end). With them local, the ELG2
question closes completely — and not in favour of any of §61/§61a/§61b.

### Three measurements

**1. The counts are exact, for the third time.** Catalogue rows in range:
ELG2 **1415707** against `util.ntracers` 1415707; LRG2 **771894** against
771894. Paper (§61b), CFS read (§46), and now the local catalogue all agree.

**2. The per-slice SHAPE of NX is correct.** §61b left this as the open item.
Comparing NX against the galaxy counts slice by slice, on the same objects:

```
ELG2  NX/count shape ratio: min 0.9931  max 1.0099  spread 1.7%
LRG2                        min 0.9948  max 1.0022  spread 0.7%
```

`frac(csv)`, `frac(count)` and `frac(NX)` agree column for column. The ~9% tilt
seen in the aggregated table is not in NX itself. **z_eff is not distorted.**

**3. The footprint is right, measured without randoms.** Galaxies sample volume
with density NX, so `Σ_gal 1/NX = ∫(1/NX)·NX dV = V` — the catalogue measures
its own effective volume:

| tracer | area used | V_NX/V_geom | implied area |
|---|---|---|---|
| ELG2 | 5924 | 1.0163 | 6021 |
| LRG2 | 5740 | 0.9878 | 5670 |
| LRG1 | 5740 | 1.0082 | 5787 |
| LRG3 | 5740 | 1.0076 | 5784 |

All within 1.6%. §58's per-tracer areas are independently confirmed, ELG2's
included.

### The resolution

`∫NX dV = N_gal` **by definition** if NX is the galaxy density, so the CSV's
1.66M was never a physical prediction to be reconciled — it is what a
*randoms-weighted mean* of NX integrates to, which is not the volume average.
The two differ by the within-slice variance of NX, largest where completeness is
most variable:

```
csv/(N_slice/V_slice):   ELG2 mean 1.1759 (1.150-1.214)
                         LRG2 mean 1.0197 (1.010-1.034)
```

**But the randoms-weighted quantity is the correct one for z_eff.** DESI 2024 III
Eq. (2.1) weights by the *squared weighted random density*, not by a volume
average. Swapping in the volume average degrades z_eff against DESI's published
values:

```
mean |err| vs DESI:   NX (current) 0.062%     N*frac/V  0.273%
                      (BGS is the driver: +0.121% -> +1.346%)
```

So both quantities are right in their place, and the 0.850 ratio §61 opened with
was comparing two things that were never supposed to be equal. **No code change
is warranted.** §61's "ELG2 is 15% low", §61a's efficiency hypothesis and
§61b's "the NX integral is the suspect" are all withdrawn.

### What is actually open

The **covariance** takes its shot-noise n̄ from the volume average
(`N_tracers × frac / V`). For an FKP-weighted estimator on a variably-complete
sample, the density entering the shot-noise floor is plausibly the *weighted*
one, which for ELG2 is 17.6% higher. ELG2 is also our worst σ agreement (fσ_r
0.57, qap 0.59), and raising shot noise raises σ — the right direction. This is
a hypothesis with a suggestive direction, not a result; it needs the FKP
shot-noise algebra done properly (§46's Eq. 10.5/10.6 route), not another ratio.

### Operational note

`/global/cfs/cdirs/desi/public/dr1/...` is mirrored at
`https://data.desi.lbl.gov/public/dr1/...` and is directly `curl`-able. The four
clustering catalogues used here are 460 MB total and downloaded in under a
minute with no MFA, no tty and no pull-from-entropy. §43's ssh recipe is only
needed for non-public paths. Filenames use `NGC`/`SGC`, not `N`/`S`.


## §62 — `nz_slices` `frac` comes from non-DR1 n(z) tables

Downloading the remaining four catalogues (BGS, QSO — the two skipped when the
download was scoped to the ELG2 hypothesis) completed the checks and turned up
something the ELG/LRG pair could not have shown.

### First, two corrections to §61c's method

**NX is correct for all six tracers.** §61c compared NX against *unweighted*
galaxy counts. DESI's n(z) is weighted, and with `WEIGHT` applied:

| tracer | NX vs count | NX vs weighted count |
|---|---|---|
| BGS | 29.3% | **2.1%** |
| LRG1 | 1.5% | 0.5% |
| LRG2 | 2.6% | 0.7% |
| LRG3 | 5.7% | 0.7% |
| ELG2 | 3.1% | 1.7% |
| QSO | 5.4% | 0.4% |

(spread of the per-slice shape ratio). BGS's apparent 29% anomaly was an
artifact of the unweighted comparison — its weights are strongly z-dependent.
NX matches the weighted galaxy density to ≤2.1% everywhere.

**§58's per-tracer areas are now confirmed for all six**, via `Σ 1/NX = V`:

| tracer | area used | implied | ratio |
|---|---|---|---|
| BGS | 7473 | 7489 | 1.002 |
| LRG1/2/3 | 5740 | 5670–5787 | 0.988–1.008 |
| ELG2 | 5924 | 6021 | 1.016 |
| QSO | 7249 | 7303 | 1.008 |

Counts also reproduce §46 exactly, including its two known offsets (BGS +26,
QSO +179; the other four exact).

### The finding

Our stored per-slice `frac` — which the **covariance** uses to build
`nbar_i = N_tracers × frac_i / V_i` — does not come from the catalogues. The
`source_file` column names DESI's published `*_nz.txt` tables, and those
describe a substantially larger sample than DR1:

| tracer | Σ Nbin (file) | DR1 N | ratio | file_area_deg2 |
|---|---|---|---|---|
| BGS | 968857 | 300017 | 3.23 | 24710 |
| LRG1 | 1209217 | 506911 | 2.39 | 20062 |
| LRG2 | 1954607 | 771894 | 2.53 | 30092 |
| LRG3 | 2087501 | 859822 | 2.43 | 20062 |
| ELG2 | 5837681 | 1415707 | 4.12 | 20704 |
| QSO | 1548236 | 856652 | 1.81 | 11181 |

1.8–4.1× the DR1 counts over areas of 11k–30k deg², none matching DR1's
per-tracer footprints. These are final-survey/forecast n(z) tables, not DR1.

Only the *shape* is consumed (`slice_fraction`; the normalisation comes from the
DR1 `N_tracers`), so this is not a factor-of-3 error. But the shape is not DR1's:

| tracer | `frac` vs DR1 weighted n(z) |
|---|---|
| **BGS** | **13.6%** |
| QSO | 8.0% |
| ELG2 | 4.9% |
| LRG3 | 3.3% |
| LRG1 | 3.0% |
| LRG2 | 2.4% |

### Status and what it touches

`frac` feeds the covariance's per-slice n̄, hence the FKP weight per slice, hence
V_eff and σ. It is **not** the z_eff path, which uses NX (confirmed correct).

Worth flagging without asserting a link, given how many hypotheses this thread
has already burned: BGS has the worst `frac` shape error (13.6%) **and** our
worst σ agreement (qiso 0.61); QSO is second on both (8.0%, 0.77). LRG2, best on
shape (2.4%), is also our best-agreeing bin (0.89–0.97). That ordering is
suggestive and now **testable**, because the DR1 catalogues are local and `frac`
can be regenerated exactly rather than inherited from a forecast table.

Not done here: regenerating the tables. That changes every training label and
the golden, so it belongs with the §53–§58 regeneration, not bolted on at the
end of a session.

### §62a — measured: the `frac` shape error costs ≤0.15% in σ

§62 flagged the ordering "BGS worst on `frac` shape (13.6%) and worst on σ
(qiso 0.61)" as suggestive and testable. Tested, by swapping `frac` for the DR1
catalogue's weighted n(z) and rerunning the Kaiser Fisher:

```
BGS    z_eff 0.2954 -> 0.2954     sigma_qiso/qap/f_sigmar/m   all +0.01%
QSO    z_eff 1.4902 -> 1.4902                                 +0.12 .. +0.15%
LRG2   z_eff 0.7058 -> 0.7058                                 +0.04 .. +0.09%
```

**The correlation is a coincidence.** A 13.6% shape error on BGS moves its σ by
0.01% — three orders below the 0.39 it would need to explain qiso 0.61.

The reason is structural: the slice n̄ is not used directly. It drives per-slice
HOD b1 and the band-averaged FKP² weight, which the Brent root-find then maps
back onto a *single* `n_eff` at z_eff (core.py's V_eff block). A redistribution
across slices that preserves the total is exactly what that mapping averages
over. z_eff is untouched for the separate reason that it consumes NX, not
`frac`.

### Consequence

`nz_slices` regeneration is **not** required for accuracy. §62's provenance
finding stands as a description — the tables really do come from final-survey
n(z) — but it is a tidiness issue, not a correctness one, and it should not be
bundled into the §53–§58 regeneration as if it mattered. If it is ever done, the
recipe is now trivial: the DR1 catalogues are local and public.

This closes the third hypothesis this thread produced about ELG2/BGS n(z), all
three refuted by measurement (§61c, §61c's covariance note, §62). The open item
from §61c — whether FKP shot noise wants the weighted density rather than the
volume average — is *not* addressed by this test, which only redistributed
`frac` at fixed definition. That one is still open.

### §62b — tested in BAO and across N, then rebuilt the tables anyway

§62a's "≤0.15%" was measured on **shapefit Fisher, fiducial cosmology,
N = N_dr1** and stated as though it covered everything. It did not. Two gaps,
both fair:

* **BAO config-space uses the slices differently.** There the per-slice n(z)
  feeds the Gaussian ξ covariance directly (`bao/config_space.py:696`), with no
  `n_eff` root-find to average over it — so §62a's compression argument, which
  is the whole reason shapefit was insensitive, does not apply.
* **Only one N was tested.** `N_tracers` is the design axis and the FKP weight
  `1/(1+n̄P₀)` is non-linear in n̄, so the error need not wash out equally across
  the 0.5×–1.5× box.

### Both tested

Swapping `frac` for the DR1 catalogue's weighted n(z):

```
BAO config-space (sigma_triplet)
  LRG2  (2.4% shape change)    <0.005%   at N = 0.5, 1.0, 1.5x
  BGS   (13.6% shape change)   -0.07 .. -0.08%,  flat in N

shapefit Fisher
  BGS    +0.04% / +0.01% / -0.00%   at N = 0.5 / 1.0 / 1.5x
  QSO    +0.16% / +0.15% / +0.15%
```

The `*_rd_fid` columns move by exactly 0.00%, which is the control: they are
fiducial values, not σ, and confirm the comparison is well-formed rather than
the patch silently failing.

So the conclusion holds — **≤0.16% in both analyses, flat across the design
range** — but it needed both tests before it was worth asserting, and the
non-linearity concern is answered rather than assumed.

### Rebuilt regardless

An input being immaterial is not a reason to leave it wrong.
`shapefit/make_nz_slices.py` regenerates the tables from the DR1 catalogues.
Two details that are not free:

* **Slice edges are preserved exactly.** `bao/core._desi_nz_geometry`
  length-checks `{tracer}_desi_nx.csv` against the post-`>0` slice count and
  *silently* falls back to `nbar_file` on a mismatch — which would revert z_eff
  to the pre-§53 convention with nothing raising. Verified after the rebuild:
  15/10/10/15/25/65 rows, matching the NX tables exactly.
* **`slice_fraction` is WEIGHT-weighted**, not a raw count fraction. DESI's n(z)
  is weighted, and for BGS the two differ by 29% (§62).

Installed for the six full-shape bins (backups at `*.prefinal.bak`). Shape change
vs the shipped tables: BGS 13.6%, QSO 8.0%, ELG2 4.9%, LRG3 3.3%, LRG1 3.0%,
LRG2 2.4%.

**`LRG3_ELG1` deliberately NOT installed.** It rebuilds to a 69.7% shape change
with `N_cat = 2898381` against `N_dr1 = 1876187` (1.54×), so the combined
`LRG+ELG_LOPnotqso` catalogue over 0.8–1.1 is not the selection behind DESI's
BAO bin count. It is also the one bin with no NX table, making `nbar_file` live
rather than inert there. BAO-only, so it blocks nothing here; do not swap it in
without resolving the 1.54× first.

### Verification after install

* z_eff vs DESI 2024 V Table 1: mean |err| **0.062%**, per-tracer values
  unchanged to four decimals. Expected — z_eff consumes NX, not `frac`.
* `tests/test_fiducial_identity.py`: 2 passed.
* Slice row counts match the NX tables for all six.

Training labels move by ≤0.16%, far below the emulator's own error, so this does
not by itself force a regeneration — but it is in place for the §53–§58 one.

### §62c — OPEN: the n(z) layer is not release-scoped

Deferred deliberately, recorded so it is not lost.

Every other part of the geometry stack takes a `dataset`: `util.ntracers`,
`tracer_area`, `ntracers_range`, `get_default_save_path`, `tracers.yaml`'s
per-release overrides (§32), even `bao/core._nz_scale_factor`. The n(z) tables
do not:

```
_NZ_SLICES_DIR = ~/data/desi/nz_slices        # flat, no dataset segment
  {tracer}_nz_slices.csv   {tracer}_desi_nx.csv

_load_nz_slice_fractions(tracer_bin)          # no dataset arg
_desi_nz_geometry(tracer_bin, nbar_file)      # no dataset arg
load_nz_slices(..., nz_slices_dir=None)       # dir override only
```

`make_nz_slices.py` (§62b) does not fix this — it is hardcoded DR1 in the
catalogue dir, the areas, the counts and the download URL (`public/dr1/.../
iron/LSScats/v1.5/`).

**Risk.** With DR2 present, `ntracers` and `tracer_area` would switch release
while `_load_nz_slice_fractions` silently returned DR1 shapes — a mixed-release
covariance with nothing raising. Same class as §58 (a fallback that never fired)
and §59 (a caller never updated).

**Fix when picked up:** (1) path convention
`~/data/desi/nz_slices/{dataset}/{tracer}_*.csv`, flat layout as a deprecation
fallback; (2) thread `dataset` through the three functions above and their ~6
call sites in `bao/` and `shapefit/`; (3) `make_nz_slices.py --dataset` with a
release → (catalogue dir, LSS version) map, **stubbed to fail loudly** rather
than silently return DR1.

Not urgent while the pipeline is DR1-only (`--dataset` is `choices=["dr1"]`),
and (3) is DR2 work, which the DR1-first rule defers. (1)+(2) are defensive and
want a deliberate caller audit — signature changes on functions shared by both
analyses are exactly what produced §30, §58 and §59.


## §63 — the projection question, at 6 tracers × 4 seeds (supersedes §57)

§57 tested whether projection effects explain the `m` correlation deficit using
one tracer, one seed and 780 iterations, and concluded they do not — "the
fourth explanation is eliminated too". It flagged its own weakness ("the third
decimal of every MCMC number above is untrusted"). The full sweep shows the
*first* decimal was untrusted as well, and the real answer is a split rather
than an elimination.

### The run

`run_mcmc_sweep.sh`, 24 jobs (6 tracers × seeds 42–45), one process each with
BLAS pinned to 1 thread, 32 walkers × 2500 iterations, 40% burn-in →
48 000 samples per chain. 409.7 min wall, zero failures, 24/24 JSONs.

Three `mcmc.py` changes made it runnable and auditable:

  - **per-seed chain files.** The sweep loop wrote every seed to the same
    `--save` path, so a 4-seed run kept one chain. Now `…_seed{N}.npz`.
  - **progress ticks at iterations 10/25/50 then every 5%**, so a wrong
    iteration budget shows up in minutes instead of after the first 5% of a
    multi-hour run.
  - **`diag` block** (acceptance, `tau_max`, `n_samples`, `niter`, `nwalkers`)
    serialised to the JSON — which is what exposed the convergence problem
    below.

### Convergence: these chains are ~5× short

```
tracer   niter   tau_max      niter/tau     acceptance
BGS      2500    213-247      10.1-11.8     0.207
LRG1     2500    224-259       9.6-11.2     0.205
LRG2     2500    221-240      10.4-11.3     0.196
LRG3     2500    235-280       8.9-10.6     0.164
ELG2     2500    226-243      10.3-11.1     0.213
QSO      2500    234-266       9.4-10.7     0.192
```

emcee's guidance is `niter > 50τ`. Every chain is at **9–12 τ**. The seed rms
below (0.03–0.17 in absolute ρ, against ρ values of 0.1–0.4) is the visible
consequence: individual cells are not resolved. Statements that survive across
all 24 chains are usable; single cells are not. **A definitive `m`-row result
needs ≈12 500 iterations** — ~34 h at this throughput, or under 6 h by widening
to more walkers across the idle cores.

### Result: two of three `m` correlations improve, one gets worse

Ratio to DESI, averaged over the six tracers, signed (so a sign flip shows as a
negative, not as spurious agreement):

```
                  F/D   ->   M/D     sign matches DESI
rho_qiso_m       0.625 ->  0.712      6/6 -> 6/6      improves
rho_qap_m        0.300 ->  0.551      6/6 -> 6/6      improves (5/6 tracers)
rho_f_sigmar_m  -0.196 -> -0.115      4/6 -> 1/6      WORSE, sign flips
```

`ρ(qap,m)` is the clean one: DESI is negative on all six tracers, we are
negative on all six under both estimators, and marginalising nearly doubles the
magnitude toward DESI. `ρ(qiso,m)` improves on 4 of 6.

`ρ(fσ_r,m)` moves decisively the wrong way. DESI has it at **+0.23 to +0.37**
on five tracers; our Fisher has it at ≈0 (+0.00 to +0.07) and marginalising
drives it *negative* on five of six. Under an absolute-value convention that
reads as improvement (0.377 → 0.553) because |ρ| grows — but it grows with the
wrong sign, which is not agreement. **This is why §63 reports signed ratios.**

### A statistic to not use

A first pass at this section quoted "mean ratio to DESI, Fisher 0.243 → MCMC
0.382" as evidence that projection helps. That is the signed mean over all 18
`m`-involving ρ, **including BGS `ρ(fσ_r,m)` where DESI's value is −0.0144**.
Dividing by it gives −1.93 (Fisher) and +1.13 (MCMC): one entry contributing a
0.17 swing to an aggregate that moved 0.14. The entire "improvement" was that
denominator.

§57 already named this trap for `ρ(qiso,fσ_r)` ("the ratio column is
meaningless there ... division by near-zero, not a 13× error") and it was walked
into anyway one section later. **Any ρ aggregate in this pipeline must exclude
|ρ_DESI| < 0.05 and must be signed.** Under that rule the m-involving mean is
0.371 → 0.338 — i.e. flat, and the honest summary is the per-correlation split
above, not a single number.

### σ: §57's one-tracer result generalises cleanly

```
sigma_qiso            0.793 -> 0.868      toward DESI
sigma_qap             0.854 -> 0.911      toward DESI
sigma_f_sigmar_frac   0.801 -> 0.849      toward DESI
sigma_m               0.916 -> 0.759      AWAY, 6/6 tracers
```

Marginalising widens the posterior relative to the peak curvature, so three of
the four σ move from under-predicting DESI toward agreement — the expected
projection signature, now confirmed on six tracers rather than one. σ(m) does
the opposite on every tracer, which is §57's result standing up.

That combination is the sharpest form of the open discrepancy: our `m` is
**too well determined and too weakly coupled** to the other three, and
marginalisation makes the first worse while partly fixing the second.

#### Correction: the `sigma_f_sigmar_frac` row used a stale DESI denominator

The tables above were aggregated from the sweep JSONs, whose `"desi"` block was
written by worker processes that had imported `desi_reference` **before** §60
landed. Checked key by key, exactly one differs from the live module:

```
  sigma_f_sigmar_frac      max |JSON - live| / live = 25.22 %
  the other nine keys                                  0.00 %
```

— §60 changed only that denominator (measured -> fiducial). Per tracer:

```
tracer   DESI in JSON  DESI live  F/D old  F/D new  M/D old  M/D new
BGS            0.2494     0.1992    0.670    0.839    0.663    0.830
LRG1           0.1251     0.1358    1.105    1.018    1.100    1.014
LRG2           0.1096     0.1151    0.979    0.933    1.035    0.986
LRG3           0.1120     0.1075    0.769    0.801    0.911    0.949
ELG2           0.0993     0.0949    0.540    0.565    0.587    0.614
QSO            0.1023     0.1186    0.743    0.641    0.799    0.689
mean                                0.801    0.800    0.849    0.847
```

Individual cells move by up to 25% (BGS 0.670 -> 0.839, QSO 0.743 -> 0.641),
**the mean does not**: 0.801 -> 0.800 Fisher, 0.849 -> 0.847 MCMC. So the
`sigma_f_sigmar_frac` line in the σ summary above stands as written, and the
projection conclusion is untouched — but the per-tracer DESI column for that one
row is stale and the corrected values are the ones here.

The forecast PLOT was never affected: it reads DESI from the live module.
Only the JSON-derived tables in this section carried the old value.

### Status of the four explanations

theory (§22), priors, free `dn`, projection (§57/§63). The first three stay
eliminated. Projection is now **partial, not eliminated**: it accounts for a
meaningful share of the `ρ(qap,m)` and `ρ(qiso,m)` deficit and none of
`ρ(fσ_r,m)`, whose sign we do not reproduce under either estimator.

Unchanged from §57: this does not block the emulator. `m` is a target we
predict, and under the production Fisher path σ(m) is the best-matching of the
four σ (0.916). The `m` *row* of the 4×4 is not validated at the ρ level.

### Provenance

The sweep ran against the pre-§62b n(z) tables — all 24 builds finished ~22:19,
the rebuilt tables installed at 23:16. §62a measured that shape change at
≤0.16% on shapefit at fixed N, well under the seed rms here, so the numbers
stand; a rerun would not move them visibly. §58 (per-tracer area) does **not**
affect these: `mcmc.py:build()` never passes `area`, so it always took the
`tracer_area()` path, before and after. §60 changes only the `"desi"` reference
block echoed into the JSONs, not the chains.


## §64 — the covar and mean pipelines define `f_sigmar` at different radii

Found while tracing what `r` means in `f σ_r`. Not a bug in anything that
currently runs; a trap sitting precisely where the bedcosmo integration lands.

### The two frames

`ShapeFit` measures every scale in units of the standard ruler, via
`s = r_d(cosmo) / r_d(fid)` (`power_template.py:664`). The sphere radius is
`r·s`, the pivot is `kp/s`, `Ap` carries `1/s³`. The two pipelines set
`fiducial` differently, so `s` behaves differently in each:

| | `fiducial` | `s` | `f_sigmar` is |
|---|---|---|---|
| covar (`core.py:744`) | `("DESI", theta_cosmo)` — the sample | ≡ 1 | `f σ_r(8)` |
| mean (`fourier_space.py:337`) | `"DESI"` — fixed | varies | `f σ_r(8s)` · tilt |

The covar template's fiducial *is* the sample, so `cosmo.rs_drag /
fiducial.rs_drag` is a number over itself. That is deliberate — it is what makes
`q ≡ 1` there so the Fisher curvature is the only meaningful content — but it
also means the two sides label different quantities with the same name.

Measured at z = 0.706:

```
case                  s   covar f_sigmar_fid   mean f_sigmar    ratio
fiducial          1.000             0.460725        0.460725   1.0000
omega_cdm=0.08    1.082             0.334282        0.250719   0.7500
omega_cdm=0.20    0.884             0.632717        0.915489   1.4469
omega_cdm=0.50    0.666             0.845678        2.450082   2.8972
h=0.55            0.817             0.449451        0.520607   1.1583
h=0.85            1.262             0.451208        0.391600   0.8679
```

`s` spans 0.17–1.84 over the `base` box (200 draws), so the sphere the mean
pipeline integrates runs 1.4–14.7 Mpc/h while the covar pipeline is pinned at 8.

### What is unaffected

The Fisher determines the FRACTIONAL error. With `J = diag(1, 1,
f_sigmar_fid, 1)` (`fourier_space.py:130`),

```
sigma(f_sigmar) / f_sigmar_fid == sigma(df)      exactly, by construction
```

and `sigma(df)` does not depend on which fiducial the template references. So
every DESI comparison is clean: `fsr_frac` (`comparison_plots.py:121`,
`compare_to_desi.py:706`) divides by `f_sigmar_fid` and recovers `sigma(df)`,
cancelling the radius. §45–§57 and §63, and every forecast plot, stand.

### What is exposed

The absolute `sigma_f_sigmar` emulator target carries the `r=8` scale, so it is
NOT in the same units as the mean emulator's `f_sigmar` label. A Gaussian
likelihood built as `(d - mu)^T C^-1 (d - mu)` with `mu` from the mean emulator
and `C` from the covar emulator mis-sizes that entry by the ratio column above.

`qiso`/`qap` have the same structure for a different reason: they are identically
1 in the covar frame, so `sigma_qiso` is already fractional, while the mean
pipeline's `qiso` is a real AP ratio against the fixed DESI fiducial. The
conversion is `sigma_abs = sigma_qiso * qiso_mean(theta)`.

`m` is the one clean entry — an additive dimensionless offset in both frames.

### Fix at assembly time

Work in fractional units throughout and multiply by the mean emulator's own
prediction, i.e. per sample

```
sigma_abs(f_sigmar) = sigma_f_sigmar / f_sigmar_fid * f_sigmar_mean
sigma_abs(qiso)     = sigma_qiso  * qiso_mean
sigma_abs(qap)      = sigma_qap   * qap_mean
sigma_abs(m)        = sigma_m
```

This needs `f_sigmar_fid` per sample, which the covar generator already records
(`fourier_space.py:199`) but does not currently ship as a target. Decide at
integration time whether to emit the fractional targets directly instead —
cleaner, but it changes the trained target set, so not a unilateral change.

Same class as §58 (a fallback that never fired) and §59 (a caller never
updated): two paths, one definitional mismatch, nothing checking the seam.


## §65 — §60's caller, in the mean plot's `f_sigmar` error bar

Found while answering where the mean plot's error bars come from. Plot-only; no
target, dataset or forecast number is touched.

Both error bars on that plot are DESI's, not ours — the mean pipeline emits
point predictions with no uncertainty. `m` reads `sigma_m` straight off the
published 4×4 diagonal and is correct. `f_sigmar` de-normalised the fractional
target back to absolute units and used the wrong denominator:

```python
err = [data[t]["desi"]["sigma_f_sigmar_frac"] * m for m, t in zip(meas, tracers)]
#                                               ^ the MEASURED value
```

§60 changed `sigma_f_sigmar_frac` from `sig[2]/vec[2]` (measured) to
`sig[2]/fid["f_sigma_s8"]` (fiducial). Multiplying by `meas` puts the
measured/fiducial factor straight back:

```
tracer   sig[2] (pub)  plotted err   ratio  meas/fid
BGS           0.09408      0.07513  0.7986    0.7986
LRG1          0.06426      0.06974  1.0852    1.0852
LRG2          0.05303      0.05565  1.0495    1.0495
LRG3          0.04730      0.04540  0.9599    0.9599
ELG2          0.03741      0.03574  0.9552    0.9552
QSO           0.04448      0.05158  1.1596    1.1596
```

`ratio == meas/fid` to every digit, which is the signature. The bar was 20%
short on BGS and 16% long on QSO — enough to change whether a residual reads as
consistent. Fixed to multiply by `published_fiducial(t)["f_sigma_s8"]`.

Third instance of one pattern (§58 a fallback that never fired, §59 a caller
never updated, §64 a fiducial set two ways, this one a denominator changed in
one place). None was found by a test. The seam check floated after §64 would
have caught §60's callers too.

Same commit, on request: the mean plot's AP panels drop the "@ DESI z_eff"
open marker (the remaining point is at our z_eff, so its offset no longer
attributes between the r_d convention and z_eff — noted in the docstring), the
f_sigmar panel drops its per-tracer Delta z annotations, and every subplot
title is now just the parameter name.


## §66 — the mean plot was two different plots wearing one title

`plot_mean`'s own docstring states the rule: DR1 data does not go on the axis,
because "whether the universe matches the fiducial is a statement about DESI,
not about this pipeline, and putting it on the same axis invites reading a
cosmological result as a code error." The AP panels obeyed it. The `f_sigmar`
and `m` panels plotted the DR1 measurement with its error bars.

So the left half asked "do we reproduce DESI's fiducial?" and the right half
asked "does DR1 agree with DESI's fiducial?" — a null test of our conventions
next to a DESI result, under one title, with no marking of which was which.

The `f_sigmar` panel was the worse of the two, because it LOOKED predictive
while being nothing of the kind. Our value there agrees with Table 11 to
+0.02% uniformly across all six tracers, so the panel was, numerically,
Table 11 vs Appendix A. Our contribution was reproducing Table 11 to two parts
in ten thousand; the visible ~1 sigma scatter was DR1 against Planck-LCDM.

### Now

All four panels are the same null test: generator vs DESI's FIDUCIAL, DR1
absent. `f_sigmar` is a percent residual against Table 11's `f sigma_s8`; `m`
is the absolute residual against 0 (Eq. 4.9 is a definition, so there is no
table entry and no ratio to form).

The `f_sigmar` and `m` points now come from `_mean_targets`, which calls
`_worker_run_mean_targets` at `FID_SAMPLE` — the ACTUAL mean-pipeline output.
The panel previously read `f_sigmar_fid` off the covar path's info dict. Those
agree to ~0.02% at the fiducial but they are not the same object (§64: the
covar template's fiducial is the sample, so its `f_sigmar_fid` is
`f sigma_r(8)`, while the mean extractor returns `f sigma_r(8s)`), and this
plot is about the mean pipeline.

Result, all six tracers:

```
D_V/r_d      -0.028% .. -0.005%
D_H/D_M      -0.003% .. +0.033%
f sigma_r    -0.015% .. +0.004%
m            -7.8e-05 .. -2.3e-05   (DESI sigma(m) = 0.051-0.167)
```

The `m` panel is scaled to the residual, not to DESI's `sigma(m)`: a +-0.051
band fills the panel and hides the 1e-5 structure that is the actual content.
The comparison to `sigma(m)` is annotated instead.

### Why `m` is 1e-5 and not 0

At the fiducial the mean pipeline's `dm` should be exactly zero — the fiducial
is its own reference. Traced: the two pipelines reach the same cosmology by
different routes.

```
covar   _to_shapefit_cosmo_params  -> omega_cdm = 0.12          (direct)
mean    _to_mean_extractor_params  -> Omega_m   = 0.3151918493  (assembled)
```

CLASS shoots for `omega_cdm` from `Omega_m` and lands on `0.1200000570`,
4.8e-7 relative. Handed a cosmology OBJECT instead, the same extractor returns
`dm = 0.000e+00` at z = 0.2954 / 0.7058 / 1.4902; through the worker's
parameter-passing path it returns `-4.5e-05`. Removing `w0_fld`, `wa_fld` or
`logA` from the passed params changes nothing, so it is the `Omega_m` route.

`_to_mean_extractor_params`' docstring says the `Omega_m` assembly exists "to
keep the mean and covar pipelines on the identical cosmology", and it does — to
5.7e-8 in `omega_cdm`. What is left is CLASS's shooting tolerance, not a
mapping error.

Magnitude: 4.5e-05 against DESI's `sigma(m)` of 0.051-0.167 is 0.0003-0.0009
sigma. Recorded because it is a SYSTEMATIC offset in the `m` labels (all six
tracers negative, monotone in z) rather than scatter, so anyone who sees it on
an auto-scaled axis should know it is the shooting tolerance and not physics.

### What this plot can and cannot say

It is a convention check and nothing more. At the fiducial cosmology the mean
pipeline returns 1, 1, Table 11 and 0 BY CONSTRUCTION, so the only thing it can
detect is a convention or implementation error — a wrong `r_d`, a wrong z_eff,
a wrong de-wiggling engine. That is worth having (it is how §53/§54's z_eff
work was verified) but it tests none of the pipeline's actual content, which is
how the four outputs VARY with cosmology and N_tracers. Nothing in this repo
currently plots that.


## §67 — `--reference fiducial|dr1` on the mean plot

§66 removed DR1 from the mean plot because it was mixed with a null test under
one title. The DR1 comparison is still worth having; it just has to be its own
plot, labelled as what it is.

```
comparison_plots.py mean --reference fiducial   -> shapefit_mean_vs_fiducial.png
comparison_plots.py mean --reference dr1        -> shapefit_mean_vs_dr1.png
```

Distinct filenames on purpose: `plots/` has no versioning and a rerun
overwrites in place, so a single name would make the two modes destroy each
other. `shapefit_mean_vs_desi.png` is retired — it named neither reference.

`plot_mean` is now one loop over `_MEAN_PANELS` with the reference chosen up
front, instead of two hand-written AP panels plus two bespoke ones. `_mean_vectors`
returns (generator, fiducial, dr1, dr1_sigma) as 4-vectors in DESI's basis, so
adding a third reference later is a fourth return value, not a fourth code path.
That structure is what §66 was really fixing: the panels diverged because
nothing forced them through a common shape.

In `dr1` mode each panel draws DESI's 1-sigma band around zero, so consistency
reads off directly rather than by comparing marker positions.

### On "MAP"

Appendix A publishes a datavector PLUS a Gaussian covariance, i.e. a Gaussian
summary of the posterior, and for a Gaussian the mean and the MAP coincide. So
"DR1 MAP values" is a fair label for those centres. The two would separate only
where the posterior is non-Gaussian — which §63 measured, and found in the `m`
row. Worth remembering if a future comparison leans on the `m` central value
rather than its sigma.

### What `dr1` mode is NOT

The generator is still evaluated at the FIDUCIAL cosmology. So the residual is
"does DR1 agree with Planck-LCDM", a DESI result — the plot's suptitle says so.
The visible features are DESI's, not ours: LRG2's D_V/r_d sits ~+5% (the
well-known DR1 low point, `desi_reference` records measured/fiducial = 0.948
there) and BGS's f_sigmar ~+25% on a ~20% error bar.

A genuine prediction test would evaluate the generator at DR1's OWN best-fit
cosmology and compare there. That needs DESI's LCDM parameter posterior;
`desi_reference` carries compressed parameters only (no omega_cdm, h, ln10A_s),
so it would mean transcribing another table. Not built, and flagged in the
`plot_mean` docstring so the gap is visible at the call site.


## §68 — `--reference dr1_bestfit`: the first mode where the generator predicts

§66/§67 established that neither existing mean-plot mode tests the pipeline:
`fiducial` is a null test by construction, `dr1` evaluates the generator at the
fiducial and so asks whether DR1 agrees with Planck-LCDM. This adds the mode
that actually predicts — generator at DR1's OWN best-fit cosmology, against
DR1's compressed measurement.

### The cosmology

`desi_reference.dr1_bestfit_cosmology()`, from DESI 2024 VII (arXiv:2411.12022)
Eq. (3.1), dataset DESI (FS+BAO)+BBN+ns10:

```
Omega_m = 0.2962 +- 0.0095    sigma8 = 0.842 +- 0.034    H0 = 68.56 +- 0.75
```

`omega_b` and `n_s` are not measured by DESI full-shape — they are priors, so
the prior centres are used (BBN 0.02218, ns10 0.9649; 2024 VII Table 1). Those
are the same numbers as `core.DEFAULT_PRIORS` because our priors came from that
table.

`ln10A_s` is not published. DESI quote `sigma8`, the mean pipeline takes `A_s`,
and linear `sigma8` scales exactly as `sqrt(A_s)` — so one Boltzmann call sets
the normalisation and a second verifies it. Recovers `sigma8 = 0.842000` and
`Omega_m = 0.296200` to the printed digits.

```
omega_cdm = 0.116404   (-3.00% vs fiducial)
h         = 0.6856     (+1.78%)
ln10A_s   = 3.147949   (+0.1116)
```

`omega_cdm` is assembled as `Omega_m h^2 - omega_b - omega_ncdm` with
`omega_ncdm` from the fiducial's single 0.06 eV neutrino — the convention
`core._to_mean_extractor_params` uses, so this does not open a second cosmology
definition (§66).

### Result

Residual (generator - DR1) in units of DESI's sigma, and per-tracer chi2 on the
full 4x4:

```
                 at fiducial                    at DR1 best-fit
tracer   DV/rd  DH/DM   fsr     m   chi2 |  DV/rd  DH/DM   fsr     m   chi2
BGS      +0.77  +0.22 +1.01 +0.19   2.50 |  +0.32  +0.27 +0.95 +0.08   2.01
LRG1     +1.33  +0.50 -0.63 -0.40   2.14 |  +0.41  +0.61 -0.65 -0.66   0.77
LRG2     +2.84  -0.43 -0.43 -0.68  11.05 |  +2.00  -0.27 -0.41 -0.94   5.59
LRG3     +0.19  -0.71 +0.37 +0.42   0.81 |  -0.61  -0.51 +0.44 +0.11   0.62
ELG2     +1.17  +1.01 +0.47 -0.91   3.91 |  +0.73  +1.18 +0.62 -1.18   5.82
QSO      +0.58  -0.15 -1.35 -1.26   4.73 |  +0.21  +0.05 -1.21 -1.61   4.19
TOTAL                              25.12 |                            19.01
```

24 dof. Moving to DR1's cosmology pulls `D_V/r_d` toward zero on five of six
tracers — the direction BAO drives the fit — and drops the total from 25.1 to
19.0.

**LRG2 remains the outlier**, +2.84 -> +2.00 sigma, the largest single chi2
contributor in both columns. That is the documented DR1 low point at z = 0.706
(`desi_reference` records measured/fiducial = 0.948 there), not something this
pipeline introduces.

### "Closure" here means the loop closes, not DESI's mock-recovery sense

⚠ Terminology. In DESI's own papers a "closure test" is usually MOCK RECOVERY:
fit simulations with a known truth and check the truth comes back (their
Fig. 6, which `desi_reference` already cites for the m_fid != 0 caveat). The
sense used here is different — the same DATA appears on both sides:

```
DR1 spectra --[DESI]--> App. A vectors --[DESI LCDM fit + BAO]--> Eq. (3.1)
                             ^                                       |
                             +---------- compare ----[OUR model]-----+
```

Consequences, both of which bound what the number above can mean:

  - **The floor is not zero.** Even a byte-identical forward model would
    recover the residual DESI's own fit left behind — one cosmology cannot
    pass exactly through 6 tracers x 4 parameters. 19.0/24 is roughly that
    scatter, not 19 units of our error.
  - **Shared errors are invisible.** Anything we get wrong the same way DESI
    does — the same de-wiggling convention, the same z_eff definition —
    closes perfectly. The test has power against a forward model that DIFFERS
    from theirs, and none against one that agrees with theirs and is wrong.

A blind test needs a cosmology from outside the loop (Planck alone, or DR2)
predicting DR1's compressed values. Not built.

### What this chi2 is NOT

Not a goodness-of-fit. Eq. (3.1) was inferred from these same compressed
measurements plus BAO, so the effective dof is well below 24, and the six
tracers are treated as independent here. Read 25.1 -> 19.0 as a RELATIVE
improvement, not as a p-value.

Three caveats carried in `desi_reference` at the definition:

  - **Not a joint MAP.** Eq. (3.1) reports marginalised means one parameter at
    a time; a vector built from them is the posterior's centre of mass, which
    equals the best-fit POINT only for a Gaussian posterior. DESI publish no
    LCDM chain here.
  - **Not independent.** Closure, not validation — see above.
  - **FS+BAO, not FS-alone.** Our compressed comparison is ShapeFit-alone; this
    cosmology carries BAO information the compressed vectors do not.

A residual in this mode therefore has three possible owners — our pipeline,
the marginalised-mean stand-in, or the FS+BAO/FS-alone mismatch — and the plot
cannot separate them.

### Plumbing

`_mean_targets(tracer, sample=None)` and `_mean_vectors(..., sample=None)` now
take a cosmology, cached per (tracer, sample) rather than per tracer. New
`desi_reference.dv_dhdm_at(z, params)` generalises `fiducial_dv_dhdm`, which
stays as the no-params path. Output: `shapefit_mean_vs_dr1_bestfit.png`.


## §69 — one DR1 mode, not two

§67 added `--reference dr1` (generator at the FIDUCIAL cosmology, against DR1's
measurement) and §68 added `--reference dr1_bestfit` (generator at DR1's own
best-fit LCDM, against the same measurement). Only the second is about this
pipeline. The first asks whether DR1 agrees with Planck-LCDM — a DESI result
that happens to share a basis with our outputs, which is exactly the confusion
§66 was written to end.

Keeping it as a named mode invited someone to run it, see a 2.8-sigma LRG2
residual, and file a bug against this repo. Removed.

`dr1_bestfit` is now simply `dr1`:

```
comparison_plots.py mean --reference fiducial   -> shapefit_mean_vs_fiducial.png
comparison_plots.py mean --reference dr1        -> shapefit_mean_vs_dr1.png
```

`shapefit_mean_vs_dr1.png` is now the §68 plot; the old file of that name (the
fiducial-cosmology comparison) is deleted rather than left to be mistaken for
the new one, and `shapefit_mean_vs_dr1_bestfit.png` is gone with the mode name.

Nothing about the §68 result changes — same cosmology, same chi2 25.1 -> 19.0,
same caveats. This is a naming and surface change only. The fiducial-cosmology
numbers survive in the §68 table as the comparison column, which is where they
belong: context for the improvement, not a mode anyone has to select.


## §70 — DESI publish the MAP, and their own chi2 at it

§68 built the DR1 cosmology by hand from DESI 2024 VII Eq. (3.1) — `Omega_m`,
`sigma8`, `H0` as three separate 1D marginals — because the chains were assumed
unavailable. They are not. The DR1 full-shape cosmology VAC is public, over the
same HTTPS route as the LSS catalogues (§62b), and it ships not just chains but
`iminuit/` posterior maximisations.

```
https://data.desi.lbl.gov/public/dr1/vac/dr1/full-shape-cosmo-params/v1.0/
  iminuit/base/desi-shapefit-all-nolya_schoneberg2024-bbn_planck2018-ns10/
    bestfit.minimum.txt
```

mirrored at `~/data/desi/dr1_fs_cosmo/shapefit_all_nolya.bestfit.minimum.txt`.

That dataset is the right one on three counts: **ShapeFit**, not the direct
velocileptors fit — the compression Appendix A is in; **full-shape alone**, no
BAO — the compressed vectors carry none either; **`-nolya`** — exactly the six
tracers this module transcribes.

Read straight off, nothing assembled or inverted:

```
omega_cdm = 0.12215781   omega_b = 0.021975539   h = 0.69875343
ln10A_s   = 3.0282331    n_s     = 0.97266507
```

Two of §68's three caveats die: it is a genuine joint MAP rather than a
centre-of-mass of 1D marginals, and `ln10A_s` is published (`logA`) rather than
inverted from `sigma8`. The FS+BAO-vs-FS-alone mismatch dies with the dataset
choice. **Closure remains** — the MAP was fitted to these same vectors.

`omch2` is CDM-only: `ombh2 + omch2 = 0.144133` against `omegamh2 = 0.144778`,
the 0.000645 difference being the single 0.06 eV species. So it maps directly
onto our `omega_cdm`, and none of §66's `Omega_m` round-trip applies here.

### Correction to §68

§68 said `omega_b` and `n_s` are "priors, so the prior centres are used" and
that their posteriors are essentially the priors. The MAP disagrees: `n_s`
0.9649 -> **0.97267**, `omega_b` 0.02218 -> **0.021976**. They are priored, not
frozen, and the fit pulls them. Do not substitute prior centres.

### The floor is now measured, not described

§68 argued the closure chi2 has a non-zero floor — even an identical forward
model recovers the residual DESI's own fit leaves. The file publishes it: the
per-tracer log-likelihoods at that MAP sum to
`chi2__..._shapefit_all_nolya = 15.224566` over the same 24 numbers.

So the excess over that floor is the part attributable to our forward model
differing from DESI's:

```
tracer   our chi2   DESI chi2   excess
BGS          2.39        1.84    +0.55
LRG1         0.54        0.64    -0.10
LRG2         3.03        3.42    -0.39
LRG3         2.20        2.11    +0.09
ELG2         5.02        4.24    +0.78
QSO          2.38        2.98    -0.60
TOTAL       15.57       15.22    +0.34
```

**+0.34 in chi2 over 24 numbers**, per-tracer excess scattering both signs
between -0.60 and +0.78. Our cosmology -> compressed-parameter map agrees with
DESI's to well inside the noise of their own fit. The progression across this
section and §68: 25.1 at the fiducial -> 19.0 at the stitched Eq. (3.1)
cosmology -> **15.57 at the published MAP, floor 15.22**.

This is the strongest validation the MEAN pipeline has had. Note what it does
NOT cover: the covar pipeline (§63's open `m`-row question is untouched), and
anything we get wrong the same way DESI does, which closes perfectly and stays
invisible.

`DR1_BESTFIT_CHI2` / `DR1_BESTFIT_CHI2_TOTAL` carry the floor so the excess is
computed rather than eyeballed; the plot's suptitle prints all three numbers.

### Not yet used

The VAC also holds `cobaya/` chains and `iminuit/` MAPs for `base_w`,
`base_w_wa`, `base_mnu`, `base_mu_sigma`, and per-tracer datasets
(`fs-bao-bgs`, `fs-bao-lrg-z0`, ...). The per-tracer MAPs would allow a
tracer-by-tracer closure test; `base_w_wa` would exercise the `w0`/`wa` cosmo
models the emulator supports but nothing has validated against data.


## §71 — should the covar-side comparison run at the fiducial or DR1's MAP?

`mcmc.py:build()` and `compare_to_desi.our_forecast` both build at the DESI
fiducial (`theta_cosmo=dict(FID)`). §70 made DESI's own ShapeFit-alone MAP
available, so the question is whether the sigma comparison should move there.

### Measured (REPT, DR1 N, all six tracers)

```
                       sigma change      mean F/D
sigma_qiso              +3.42 %      0.794 -> 0.821
sigma_qap               +3.33 %      0.855 -> 0.883
sigma_f_sigmar_frac     +2.08 %      0.800 -> 0.817
sigma_m                 +1.40 %      0.916 -> 0.929
```

Per tracer +0.66% (ELG2 sigma_m) to +4.93% (QSO sigma_qiso), all POSITIVE, so
all toward DESI — we under-predict. `z_eff` moves <=0.13%.

Context for the size: §63's Fisher-vs-MCMC gap is 5-20% and its per-seed rms on
individual sigma is ~2-3%. This shift is at or below the noise already in those
chains, and changes no conclusion in §57/§63.

### The test moved BOTH the covariance and the derivatives

That is NOT DESI's configuration. Their sigma come from fitting DR1 against an
EZmock covariance built at AbacusSummit c000 — the fiducial, which §4.7 item 10
notes is simultaneously the grid and the ShapeFit template cosmology. Only the
THEORY and its derivatives sit at the best fit.

`build_shapefit_likelihood` uses one `theta_cosmo` for both, so three configs
exist and only two have been measured:

| | covariance | derivatives | measured |
|---|---|---|---|
| current | fiducial | fiducial | yes |
| MAP everywhere | MAP | MAP | yes, +1.4 to +3.4% |
| DESI-matching | fiducial | MAP | **no** |

The sign of the third is NOT predictable from the second: `C` and `dP/dtheta`
both scale with amplitude and partially cancel, so moving the derivatives alone
could push sigma the other way. `core.build_shapefit_likelihood(cov_override=)`
is the existing hook if it is ever built — it was added to substitute DESI's
own covariance in.

### Scope

This is a question about the VALIDATION COMPARISON, not about the pipeline.
Training data is unaffected: every sample carries its own cosmology with its own
self-consistent covariance, and it is the mean/covar consistency WITHIN a sample
that matters there (§64, §66). No emulator output changes based on the answer.

### Decision

Do not rerun the sweep for this alone — 6.8 h to move numbers by less than their
own seed noise. If the converged m-row run happens (§63: ~12500 iterations),
switch to the MAP then; it is free at that point and better motivated, since the
data was taken in the real universe rather than the fiducial one. Left as-is
for now, deliberately, so §63's numbers stay comparable to §57's.


## §72 — the convergence rerun: stop on tau, not on a budget

§63's sweep ran a fixed 2500 iterations and landed at 9-12 tau against emcee's
`niter > 50*tau`. The obvious fix — pick 12500 instead — is the same mistake
with a different constant, because **tau's ESTIMATE grows with chain length**.
A Kaiser smoke run makes it visible:

```
    60/200   tau  6  (9.3x)
   110/200   tau 13  (8.4x)
   160/200   tau 19  (8.2x)
   200/200   tau 24  (8.3x)
```

`niter/tau` sat at 8-10 throughout, however far it ran. Any fixed budget chosen
against today's tau can still finish short.

### What changed in `mcmc.py`

`run_emcee` now checks tau every `max(50, niter//40)` iterations and stops on
emcee's two-part criterion — `niter > 50*tau` AND `|tau_prev - tau|/tau < 0.01`.
Both must hold: long enough, and the estimate itself has settled. `NITER` is
therefore a **ceiling**; a job that exits early converged and one that reaches
the ceiling did not, recorded per seed as `converged` / `converged_at`.

Burn-in is now a fraction of what ACTUALLY ran, not of the requested budget —
an early stop would otherwise discard the wrong slice.

`--cosmology dr1_map|fiducial`, defaulting to the MAP (§70/§71). `fiducial` is
kept so §57/§63 stay reproducible rather than becoming unrecoverable history:
`COSMO=fiducial NITER=2500 ./run_mcmc_sweep.sh`.

Chains checkpoint to `*_seed<N>_partial.npz` every 1000 iterations and are
deleted when the seed finishes. At a 20000 ceiling this run is up to ~55 h and
the JSON is only written at exit; losing 40 hours to a reboot was not an
acceptable failure mode.

### Two corrections to what was said before

**"~6 h by widening to more walkers" was wrong**, twice over. The 50-tau rule
constrains chain LENGTH IN ITERATIONS, and tau is measured in iterations too —
more walkers buys effective sample size, not convergence. And there are no idle
cores to widen into: the box is a Threadripper 3975WX, **32 physical** cores
(64 threads), and the sweep's 24 jobs already sit inside that. 48 jobs would
oversubscribe and slow every job ~1.5x.

**S63's outputs were archived, not left in place.** `comparison_plots._load_mcmc`
GLOBS the logs directory, so 24 fiducial-cosmology JSONs sitting beside the new
MAP-cosmology ones would have been unioned into single error bars mixing two
input cosmologies. Moved to `archive/s63_fiducial_2500/` with a README. The glob
is non-recursive, so the subdirectory is not picked up.

### Launched

2026-08-04 17:35:56, 24 jobs (6 tracers x seeds 42-45), REPT, `dr1_map`,
ceiling 20000, burn-in 0.4.
`logs/mcmc_sweep_20260804_173556/`.

Expect ~55 h if the ceiling binds. Given tau grew from 213-280 at 2500
iterations and keeps growing, **the ceiling binding is the likely outcome, not
the exception**. That is still worth running: at 20000 iterations with tau ~400,
effective sample size is ~32*20000/400 = 1600 per seed, ~6400 over four — ample
for sigma and rho at the 1-2% level — and 40% burn-in of 20000 is 20-27 tau,
which is ample burn-in even if the 50-tau reliability rule for the tau ESTIMATE
is not met. Report `converged` honestly either way; do not describe a
ceiling-limited run as converged.


## §73 — §64 resolved from DESI's source: the `Ap` convention, and our `J` is right

§64 flagged that desilike implements two ShapeFit amplitude conventions and we
did not know which DESI's published 4x4 is in:

```
'Ap'       df = f*sqrt(Ap) / (f*sqrt(Ap))_fid      <- what our J assumes
'fsigmar'  df = f_sigmar / f_sigmar_fid            <- adds a dm-dependent term
```

They differ by up to 22% at |dm| ~ 0.1, and the difference feeds exactly
`sigma(f_sigmar)` and `rho(f_sigmar, m)` — the two entries §57/§63 could not
reproduce. §64 could not settle it and warned that tuning the coefficient to
close the gap would be the §33r error-cancellation trap.

**Settled by reading DESI's likelihood**: `cosmodesi/desi-kp-cosmological-
likelihoods` @ `7d51f4f86dc3bee6bf10f1a684913c943a89a844`, file
`dr1/cobaya/desi_shapefit_bao_all.py` lines 168-178 (sha256
`f492d1fd...bb39431`). Found via the MAP file's own column header,
`chi2__desi_y1_cosmo_bindings.cobaya_bindings.desi_shapefit_all_nolya`.
Archived at `~/data/desi/dr1_fs_cosmo/desi_kp_likelihood_7d51f4f8/`:

```python
elif param == 'df':
    flattheory[iparam] = shapefit['f_sqrt_Ap'][idx] / self._template['f_sqrt_Ap_fid'][idx]
elif param == 'dm':
    flattheory[iparam] = shapefit['m'][idx] - self._template['m_fid'][idx]
```

```python
Ap = 1. / s**3 * pk_dd_interpolator(kp)
f  = pk_tt_interpolator.sigma8() / pk_dd_interpolator.sigma8()
f_sqrt_Ap = f * Ap**0.5
```

DESI's compressed parameters ARE `(qiso, qap, df, dm)` in the **`Ap`
convention**. No `sigma_r`, no `exp(dm/2a)` correction. So `f_sigmar = df *
f_sigmar_fid` is a pure rescaling by a constant, `J = diag(1, 1, f_sigmar_fid,
1)` is correct, and **there is no missing off-diagonal term**. §64's concern is
withdrawn.

Two consequences:

  - The §72 sweep now running is measuring the right quantity. Had this gone the
    other way, 54 h would have bought a more precise wrong number.
  - The published "f sigma_s8" column is that same `df` relabelled against the
    FIDUCIAL value, which independently confirms §60's fix (divide by Table 11,
    not by the measurement) and §65's follow-on.

Two provenance caveats, since §73 and §74 both rest on this file.

  - The file read is the BASE class. The likelihood behind our MAP,
    `desi_shapefit_all_nolya`, is GENERATED by `generate_files_shapefit_bao.py`
    as `class desi_shapefit_all_nolya(desi_shapefit_bao_all)` with a different
    `tracers` list and `observable_name`, overriding no methods — so
    `get_flattheory` and `_get_f_m` are inherited unchanged. There is no
    committed file of that name to read directly.
  - The repo is `init repo` 2026-01-08 with one edit since; DR1 published
    2024-11. So this is a LATER RELEASE of the DR1 likelihood, not provably
    byte-identical to the code that produced the published chains. The
    convention is structural and desilike's separate observables corroborate
    it, but the pin is not "the code that made these numbers".

Corroborating detail: desilike's own `ShapeFitCompressionObservable` accepts
`quantities` from `['m', 'n', 'f_sqrt_Ap', 'dm', 'dn', 'df', 'DM_over_rd', ...]`
— **no `fsigmar`**. That name belongs to `StandardCompressionObservable`
(`['fsigmar', 'df', ...]`), the fixed-template compression. The two conventions
are not interchangeable and desilike keeps them in separate observables.

### Opened while reading: DESI de-wiggle with `peakaverage`, not `wallish2018`

```python
filter = PowerSpectrumBAOFilter(pk_dd_interpolator, engine='peakaverage',
                                cosmo=self.fiducial, cosmo_fid=self.fiducial)
```

That filter is what defines `m` in their cosmology -> compressed map, which is
the same map our MEAN pipeline implements — and we pass `with_now="wallish2018"`
at every construction site, on the understanding that it is DESI's choice
(`project_bao_dewiggling_engine`). At the fiducial the engines differ by 0.092 in
`m_fid`, which is 1.4x LRG2's sigma(m).

`dm = m - m_fid` is a DIFFERENCE with both terms on the same engine, so much of
the offset should cancel; the §70 closure test passing at chi2 15.57 vs DESI's
15.22 is evidence that it largely does. Measured separately — see §74.

Two smaller differences in the same function, not yet chased:

  - DESI's `Ap` uses `pk_dd_interpolator(kp)` — WITH wiggles. desilike's
    extractor uses `pknow_dd_interpolator(kp)`. At kp = 0.03 the wiggle
    contribution is small but not zero.
  - DESI's `f` is `sigma8(theta-theta) / sigma8(delta-delta)`, a ratio of
    velocity to density amplitudes, not a growth-rate derivative.


## §74 — the `peakaverage` question: measured, negligible, keep `wallish2018`

§73 found DESI's compressed likelihood de-wiggling with `engine='peakaverage'`
while every construction site here passes `with_now="wallish2018"`. The engines
differ by 0.092 in `m_fid`, 1.4x LRG2's sigma(m), so this needed a number.

Measured at DESI's ShapeFit-alone MAP (§70), all six tracers:

```
tracer    z_eff |  dm wallish  dm peakavg      diff | sig(m)  diff/sig
BGS      0.2954 |    +0.02507    +0.02901  +0.00394 | 0.1672    +0.024
LRG1     0.5095 |    +0.02504    +0.02900  +0.00396 | 0.0699    +0.057
LRG2     0.7058 |    +0.02502    +0.02900  +0.00398 | 0.0690    +0.058
LRG3     0.9185 |    +0.02500    +0.02900  +0.00399 | 0.0591    +0.068
ELG2     1.3168 |    +0.02499    +0.02899  +0.00400 | 0.0660    +0.061
QSO      1.4902 |    +0.02500    +0.02899  +0.00400 | 0.0513    +0.078

f_sigmar: +0.36% uniformly, against sigma of 10-25% -> 0.02-0.05 sigma
```

**+0.004 in `dm`, 0.02-0.08 sigma.** The 0.092 `m_fid` offset cancels almost
entirely, which is what `dm = m - m_fid` with both terms on one engine predicts.
The residual is nearly z-independent (+0.00394 to +0.00400 across z = 0.30-1.49),
consistent with a fixed shape difference rather than anything evolving.

This also explains why §70's closure test passed at chi2 15.57 against DESI's
15.22 despite the engine mismatch: at 0.02-0.08 sigma per tracer it cannot move
a 24-number chi2 appreciably.

### Decision: keep `wallish2018`

Two reasons beyond the size of the effect.

  - `peakaverage` is NUMERICALLY UNSTABLE in this repo's BAO path — it crashed
    chaotically (w0 sensitivity at 1e-9) and mislabelled sigma by ~2x, which is
    what the 2026-07-16 fix was for (`project_bao_dewiggling_engine`). Adopting
    it in shapefit to chase a 0.05-sigma agreement would trade a negligible
    systematic for a known instability.
  - Switching would invalidate every existing mean label and force a full
    regeneration, for a shift far below the sigma on the quantity.

Recorded so this is not rediscovered as a suspected bug. If a future comparison
needs sub-0.05-sigma fidelity on `m`, the engine is the first thing to revisit.

### Caveat

Measured at ONE cosmology (the MAP). The offset is nearly constant across z,
which suggests stability, but nothing here shows it stays 0.004 across the full
prior box. The training data spans omega_cdm U[0.01, 0.99]; if the engines
diverge more at the extremes, the effect on training labels is unmeasured.


## §75 — correction to §73/§74: wallish2018 was never sourced for full-shape

§73 and §74 framed DESI's `peakaverage` as conflicting with "DESI's fiducial
choice". That framing is wrong, and the mistake is worth recording because it
came from applying a BAO-side source to the full-shape side.

### What the source actually says

`project_bao_dewiggling_engine` cites Chen et al. 2024, *BAO Theory and
Modelling Systematics for the DESI 2024 results* (arXiv:2402.14070) §8(v):

> "The **DESI BAO template** is constructed following the method of Wallisch
> (2018)"

and §7.4, which twice calls Wallisch 2018 "our fiducial". That is the **BAO
systematics paper**, about the **BAO template**. It says nothing about the
ShapeFit compression, and does not extend to it.

### Where shapefit's choice came from

The build plan specifies `with_now="wallish2018"` with the note *"explicit
with_now (spelling 'wallish2018')"*, and `core.py:10` records the reason as
**"`with_now` MUST be explicit — the desilike [default]"**. The justification on
record is *do not silently inherit the library default* — which is sound, and is
the §33-era lesson — NOT *this is the engine DESI's full-shape analysis uses*.
The engine itself was carried over from `bao/`.

So there is no contradiction between the notes and DESI's source. DESI use
different engines in different analyses, and this repo's shapefit choice was
inherited, never independently sourced for full shape.

### A distinction §73/§74 blurred

| ours | DESI's equivalent | their engine |
|---|---|---|
| `fourier_space.py:337` extractor -> MEAN path | `_get_f_m` in the compressed likelihood | **peakaverage** (read at 7d51f4f8) |
| `core.py:747` template -> COVAR path | their full-shape FITTING template | **unknown** |

§73's finding and §74's measurement both concern the MEAN path only. What DESI's
full-shape fit template used is a separate, unanswered question — and desilike's
default there is also `peakaverage`, so if they did not override it, the covar
path differs too. §74 measured `dm` and `f_sigmar` from the EXTRACTOR; it says
nothing about the covariance.

### What still stands

§74's decision to keep `wallish2018` is unaffected, but its reasons narrow to
the two that do not depend on the mis-framing:

  - the measured mean-path effect is 0.02-0.08 sigma, far below anything that
    matters;
  - `peakaverage` is the engine that crashed chaotically and mislabelled sigma
    ~2x in the BAO path, so adopting it repo-wide trades a negligible
    systematic for a known instability.

What is NOT still standing is any claim that wallish2018 is what DESI use for
ShapeFit. We do not know that, and for the compressed map we now know the
opposite.

### Open — RESOLVED in §76

Find what `with_now` DESI's full-shape FITTING pipeline used (their FS fit
configs, not the compressed-cosmology likelihood read in §73). If it is
`peakaverage` there too, the covar path's engine is unsourced in the same way,
and the §74 measurement does not cover it.

§76: it IS `peakaverage`, and not by configuration — desilike's REPT class
overrides `with_now` unconditionally, so both DESI's fit template and ours were
forced there regardless of what either passed. The `with_now="wallish2018"` in
the covar path never took effect. The table above resolves to: mean path
peakaverage (matched to §73 by the §76 switch), covar path peakaverage
(always was).


## §76 — §75's open question, answered from desilike's source: REPT forces `peakaverage`, and our `with_now` was never in effect

§75 left one question open: what `with_now` did DESI's full-shape FITTING
pipeline use? It is not answerable from their configs, because **the theory
class overrides the config.**

### The mechanism

`REPTVelocileptorsPowerSpectrumMultipoles.initialize` (desilike
`full_shape.py:1416`):

```python
self.template.init.update(with_now='peakaverage')
```

Unconditional `.update()`. Compare `bao.py:81`, which uses
`setdefault('with_now', 'peakaverage', if_none=True)` and therefore RESPECTS an
explicit caller choice. The same unconditional override appears in
`FOLPSAXPowerSpectrumMultipoles` (2310) and in PyBird when
`with_nnlo_counterterm` is on (1688, 1953).

`core.py` builds the template with `with_now=...` and then hands it to
`theory_cls`. So the argument is overwritten for every theory DESI or we would
plausibly use, EXCEPT Kaiser. Measured on the real production object
(`mcmc.build("LRG2", theory, cosmo="dr1_map")`):

```
rept    -> template.with_now='peakaverage'   PeakAveragePowerSpectrumBAOFilter
kaiser  -> template.with_now='wallish2018'   Wallish2018PowerSpectrumBAOFilter
```

### Three consequences

1. **The covar path has always been `peakaverage`.** Every covar training set,
   every Fisher sigma, and the §72 chains running now. `with_now="wallish2018"`
   at the template was inert in production from the day it was written.
2. **This answers §75 favourably.** DESI's full-shape baseline IS desilike REPT
   (2024 V §4.7 item 2, velocileptors/EPT). Their fit template was forced the
   same way ours was. The covar path already agrees with DESI — silently, and
   for a reason neither analysis chose.
3. **Kaiser-vs-REPT deltas were never clean.** Any sigma difference attributed
   to the theory model also contained a de-wiggling engine swap. This affects
   `validate_forecast.py`'s sensitivity checks and Kaiser smoke comparisons —
   not production numbers.

### Decision: `peakaverage` everywhere (mean path switched)

The mean path (`fourier_space.py` extractor, no theory class) was the only place
`wallish2018` was ever live — and it is the one place DESI are known to use
`peakaverage` (§73). Leaving it would make the two halves of this pipeline
disagree with each other AND with DESI. Switched.

§74 declined this switch for two reasons. Both are now void:

  - *"forces a full regeneration"* — the regeneration is already required for
    §58 (the per-tracer footprint never reached the generators), so the switch
    is free if it lands first.
  - *"`peakaverage` is numerically unstable"* — that was a BAO-path finding
    (`project_bao_dewiggling_engine`). It does not transfer. See below.

Note the covar-side edit is documentation, not a change: it is bit-identical
under REPT (verified above) and only makes Kaiser agree with REPT.

### The stability probe (`probe_dewiggle_engine.py`), LRG2 and QSO

§74's caveat — "measured at ONE cosmology" — became load-bearing once the switch
was made, so it was tested across the prior box: MAP + 8 corners of
(`omega_cdm`, `h`, `ln10A_s`) + 4 interior points, both engines.

**Robustness — identical, so the engine is not the variable:**

```
peakaverage : 8/13 ok   FAILED at oc0.99 (all 4 corners), oc0.6_mid
wallish2018 : 8/13 ok   FAILED at the SAME five points
```

Both tracers, same five. That is CLASS failing on absurd cosmologies
(`omega_cdm` >= 0.6), not de-wiggling.

**Smoothness — `wallish2018` is the chaotic one HERE.** Nudging `omega_cdm` by
1e-9 relative (the BAO path's crash signature was exactly this: labels jumping
under a 1e-9 nudge):

```
                          LRG2       QSO
MAP           peakaverage 5.57e-05   5.53e-05
              wallish2018 6.50e-04   6.30e-04    12x
oc0.01_h0.2   peakaverage 2.26e-06   2.28e-06
              wallish2018 5.67e-04   5.67e-04   250x
oc0.05_mid    peakaverage 2.03e-06   1.70e-06
              wallish2018 2.58e-04   3.24e-04   127-190x
```

The instability §74 feared does not transfer to the shapefit mean path; the
inequality runs the other way, by 12-250x. Two honest caveats: both engines sit
far above the ~1e-9 an exactly-smooth function would give, so both have a
numerical noise floor and only their RATIO is being compared; and the metric is
per-label relative, which inflates `m` because `m` is near zero at the MAP.

**Agreement — §74's "0.02-0.08 sigma" is a MAP-only number:**

```
            LRG2 absmax    QSO absmax
qiso        0.000000       0.000000     (AP geometry: engine-independent)
qap         0.000000       0.000000
f_sigmar    0.996264       1.361711
m          17.113941      17.114457
```

At the MAP the engines agree to +0.004 in `m` (§74). In the far corners they
differ by up to **17**. The engine choice is nearly irrelevant near the data and
enormous at the box edges — which is where emulator training samples mostly
live. This is the strongest argument for matching DESI rather than picking on
aesthetics: at the corners there is no small-difference excuse.

### A defect probed for and NOT found

At the exact corner `oc=0.01, h=0.2`, `wallish2018` returns `f_sigmar` =
**0.000000** and `m` = -19.08 while `peakaverage` returns finite values. Zero is
finite, so `_worker_run_mean_targets`'s `np.isfinite` guard passes it — the
label would enter training silently.

Scanned all existing mean training data for it: **0 occurrences in 9072 labels**
(v1 3072, v2 6000; minimum `f_sigmar` ~1e-5 in v1/v2, never 0). The pathology is
a measure-zero box corner that random sampling does not hit exactly. Recorded as
a latent edge case, not a live data defect, and moot after the switch.

### Follow-ups

  - The `mcmc.py --cosmology dr1_map` / `comparison_plots.py --reference dr1`
    naming mismatch (same cosmology, two spellings; §69 renamed one and not the
    other). Deliberately deferred: the 24 running jobs write `"dr1_map"` into
    every diag record. Add `dr1` as an alias in both after the sweep.
  - Regenerate golden + v2 with §58 AND this switch in, together.
  - Re-examine any Kaiser-vs-REPT sigma delta recorded before this entry.


## §77 — §62c done: the n(z) layer is release-scoped, and the last uniform FKP pivot is gone

Two of the long-standing open items, landed together because they touch the
same layer. Behaviour-preserving: `benchmark_desi.py` reproduces §53's numbers
exactly (mean |err| 0.062%, max 0.121%, all six pivots matching Eq. 8.4).

### §62c — `dataset` threaded through the n(z) layer

Every other release-scoped lookup (`ntracers`, `tracer_area`,
`get_default_save_path`, `tracers.yaml` overrides) took a `dataset`. The n(z)
tables did not, so with DR2 present `ntracers` would switch release while
`_load_nz_slice_fractions` silently returned DR1 shapes.

**(1) Release-scoped path.** New `util.nz_slices_path(filename, dataset)`:
`{base}/{dataset}/{filename}`, with the flat pre-§62c layout accepted ONLY for
dr1 and only with a `DeprecationWarning`. For any other release a missing
scoped directory RAISES rather than falling back — flat *is* dr1, so silently
serving it to DR2 is the bug being fixed.

It lives in `util.py`, beside the other release-scoped lookups, and NOT in
`bao/core.py`: `bao/fkp_analytic_cov.py` needs it too, and a bare
`import core` there resolves to `shapefit/core.py` whenever cwd is `shapefit/`
— the exact collision the build plan warns about.

**(2) `dataset` is keyword-only and REQUIRED** on `_load_nz_slice_fractions`,
`_desi_nz_geometry` and `fkp_analytic_cov.load_nz_slices`. A default of "dr1"
would have preserved the very failure mode being fixed (a DR2 caller that
forgets still gets DR1); with no default, a missed call site is a `TypeError`
at import-adjacent time instead of a subtly wrong covariance. All 14 call sites
audited and updated; `_compute_v_eff_fkp` gained the parameter, every other
caller already had a release in scope.

**Found while threading:** `_DESI_NX_CACHE` was keyed on `tracer_bin` alone, so
a DR2 run following a DR1 run *in the same process* would have been served DR1
rows from cache even with the paths fixed. Key is now `(dataset, tracer_bin)`.

**(3) `make_nz_slices.py --dataset`** with a `_RELEASES` table holding dr1
only. Anything else exits with a message naming what would have to be audited
first (catalogue stems, slice edges, areas, counts, download URL). Stubbed to
fail loudly, per §62c — the danger is emitting DR1 tables into a `{dataset}/`
directory that then looks populated. Output is now release-scoped too.

The 13 live tables were COPIED (not moved) into `nz_slices/dr1/`, verified
byte-identical. The flat originals still resolve via the dr1 fallback, so
nothing depends on the copy; they are now dead weight and can be deleted once
you are satisfied.

### The last uniform FKP pivot (§54's open item 2)

`fkp_analytic_cov.P_FKP_DEFAULT = 1.0e4` — LRG's pivot — was reaching BGS, ELG
and QSO through the two `fkp_analytic_cov()` call sites in `compare_to_desi.py`,
which passed no `P_FKP`. That is a 1.43x error in `n*P0` for BGS, 2.5x for ELG,
1.67x for QSO.

New `fkp_analytic_cov.fkp_p0_for(tracer)` reads `fkp_p0` from tracers.yaml, and
both call sites now use it. `config_space._pivot` (which §55 had already fixed
for the config-space path) now delegates to the same helper, so there is ONE
definition of the lookup rather than two copies drifting.

`P_FKP_DEFAULT` stays as the last-resort default for the one caller with no
tracer in hand (a synthetic single-slice self-test at `config_space.py:486`).

**A bug written and caught in the same session:** the first `fkp_p0_for` passed
`analysis="bao"` to `get_tracer_config` and wrapped it in `except Exception`.
But `LRG3` is shapefit-only — bao uses the combined `LRG3_ELG1` — so the lookup
raised, the broad `except` swallowed it, and LRG3 silently took the fallback
pivot. It happened to be the right number (10000), which is exactly why it
would have survived review. `analysis` is no longer passed, config errors
propagate, and only a genuinely missing `fkp_p0` warns.

### Also: §76 stragglers

Three `wallish2018` sites §76 missed, all live (Kaiser templates and a direct
`PowerSpectrumBAOFilter`): `compare_to_desi.py:519`, `:575`,
`validate_mean.py:240`. Now `peakaverage`. The `bao/core.py:1918` site is
deliberate and stays — the BAO template is where Wallisch 2018 IS sourced
(Chen et al. 2024 §8(v)) and where `peakaverage` was unstable.

### Status of the three coupled quantities (closes §50's table)

  - `fkp_p0`: Eq. (8.4) everywhere, including the analytic-cov path. Done.
  - n̄: the ~23% gap was the footprint (§54), fixed.
  - z_eff: 0.062% mean against DESI's published values, at the §51 reference.

### Not done here

  - The mesh norm in the covariance path (§46/§47).
  - The covariance's THIRD n(z) (`load_nz_slices`, N*frac/V) is still not
    routed through `NX`.
  - LRG3's residual density ratio, 0.629 (§54).


## §78 — the seam check: the mean/covar consistency test, built and passing

Four of the last five findings were the same shape — a quantity BOTH pipelines
consume, changed on one side — and every one was caught by hand, late, after it
had already contaminated data:

```
S42  z_eff frozen at the fiducial in the mean path, derived per sample in covar
S58  the per-tracer footprint reached the covar path and not the generators
S60  a correction applied to one path's f_sigmar and not the other's
S64  the two paths APPEARED to define f_sigmar at different radii
S76  an explicit with_now honoured by one path, silently overridden in the other
```

That is a mechanical class of bug, so `seam_check.py` is the mechanical check.

### What it asserts

Per tracer, at two cosmologies (DESI's MAP and a deliberately off-fiducial
point — a seam that agrees only at the fiducial, as §42's did, passes a
fiducial-only test):

| seam | mean side | covar side |
|---|---|---|
| tracer area | `tracer_area(t, dataset)` | same |
| n(z) table | resolved path | same |
| cosmology | `_to_mean_extractor_params` -> CLASS | `_to_shapefit_cosmo_params` -> CLASS |
| z_eff | `_mean_z_eff_for_sample`, as the worker calls it | `build_shapefit_likelihood`'s `info["z_eff"]` |
| de-wiggle engine | `extractor.with_now` | `template.with_now` AFTER `theory_cls` |
| f_sigmar radius | `extractor.r` | `template.r` |

The engine row reads the template *after* `theory_cls` has had it, which is the
only way §76's override is visible — reading the constructor argument would
have shown agreement while the objects disagreed.

Defaults to Kaiser: none of the checked quantities depend on the theory model,
and it is far cheaper. `--theory rept` for the production path.

### Result: 16/16, LRG2 and QSO, both cosmologies

### What it found on the first run

The cosmology seam FAILED at a 1e-10 tolerance: `omega_cdm` differed by
4.7e-7 relative, and `Omega_m`, `rs_drag`, `sigma8` with it.

This is not a bug, and the distinction matters. The covar path hands cosmoprimo
`omega_cdm` directly; the mean path cannot — the extractor's pipeline exposes no
`omega_cdm` — so it hands over `Omega_m` and CLASS SHOOTS to recover the rest.
One route goes through a nonlinear solve, so the two cannot agree bit-for-bit,
and the residual is the shooting tolerance. **It is the same residual that makes
`m` come out at 1e-5 rather than 0 in the mean plot's fiducial null test (§66)** —
two symptoms, one cause, now pinned in a test instead of rediscovered.

Tolerances therefore split by KIND rather than being loosened globally:

  - `_RTOL_PASSTHRU = 1e-12` for parameters passed straight through on both
    sides (`omega_b`, `h`, `n_s`) — these must be bit-equal and are;
  - `_RTOL_SHOOT = 5e-6` for CLASS-solved quantities: 10x the observed 5e-7
    residual, while a genuine mapping error is far larger — dropping
    `omega_ncdm` from the `Omega_m` assembly (the bug
    `_to_mean_extractor_params` exists to prevent) shifts `omega_cdm` by ~6e-4,
    i.e. 5e-3 relative, a thousand times the tolerance.

The report prints each relative gap against its tolerance, so a seam drifting
toward its limit is visible before it becomes a failure.

### What this does NOT do

It is a CONSISTENCY test, not a validation: both paths can be wrong together and
it stays silent. Correctness against DESI lives in `benchmark_desi.py` (published
z_eff/area/pivots) and `validate_forecast.py`.

It also only covers quantities both paths currently share. It would NOT have
caught §65 (a stale denominator in plotting code, which is neither path) or §63's
misuse of a signed mean. Run it before every regeneration, not instead of
thinking.


## §79 — the reference tables are 39 KB; vendor them and the forecast needs no downloads

Two things landed: `init_desi_data.py` (fetch every DESI input over public
HTTPS) and, more usefully, the realisation that most of what a fresh machine
needs is tiny and already derived.

### `init_desi_data.py`

Public and anonymous — no NERSC account, no MFA, no DTN pull. The recipe in
`project_shapefit_bundle_blocker` (scp from dtn01) was an outage workaround from
when `data.desi.lbl.gov` was Spin-backed and down; both endpoints return 200 now.

Groups, measured (`--dry-run` HEADs every URL): `lss` 1.12 GB, `randoms` 20.9 GB
at nran=2, `bao` 3 MB, `fs` 4 MB, `cov` 13 MB.

Validated by pointing it at this box: the manifest resolved all 62 non-random
files to the exact bytes on disk. That is what caught a wrong FS bundle name —
known-local files showing as missing. (`likelihood_shapefit_spectrum-poles-
rotated+bao-recon_syst-rotation-hod-photo_*` is a different, 35 KB product; the
code loads `likelihood_spectrum-poles-rotated_syst-hod_*`.)

Two traps handled: DESI serves `+` as `%2B` while every consumer here globs for
a literal `+`, so the encoding applies to the URL only; and `--force` unlinks
first, because `curl -C -` against a complete file resumes to a no-op.

### The randoms are NOT required — and the reason matters

The claim that the 20.9 GB was needed for the `_desi_nx` tables was wrong.
`NX` and `WEIGHT` are columns in the `clustering.dat.fits` catalogues too.
Measured, z_eff vs DESI 2024 V Table 1, six tracers:

```
S1 randoms + NX randoms   0.062% mean   0.121% max   <- the shipped tables
S1 data    + NX randoms   0.064%
S1 randoms + NX data      0.117%
S1 data    + NX data      0.111%
(pre-S53, for scale:      0.313% mean, 0.653% max)
```

`S1` from the data costs nothing; `NX` from the data costs everything. The
mechanism, and it is not noise:

  - `S1` is a SUM of weights. Data and randoms differ by a constant 0.0772
    (~1/13, the density ratio) which cancels identically in Eq. (2.1)'s
    normalised ratio. Its residual 0.30% z-scatter sits at the 0.36% Poisson
    floor (77k objects/slice) — unbiased, just noisier.
  - `NX` is a mean of a DENSITY weighted by the objects themselves. Galaxies
    preferentially occupy high-`NX` regions, so the data-weighted mean is
    <n^2>/<n> rather than <n> — biased 4.8% high. Randoms sample the SELECTION
    FUNCTION, which is exactly what Eq. (2.1) means by `n_ran`.
  - The bias is z-DEPENDENT (0.41% scatter), which is why it survives the
    ratio. The two tracers that degrade most, LRG3 (0.9185 -> 0.9199) and ELG2
    (1.3168 -> 1.3199), are the ones with the steepest n(z) evolution across
    their bin — the same LRG3 shape sensitivity §54 flagged.

Same object-weighted vs selection-weighted distinction as §48's retracted "29%
low" and §50's 1.394-vs-1.227. There is no reweighting that recovers the
selection function from the data alone, and inventing a correction factor is
exactly the kind of fudge this project rejects.

### Vendoring: 39 KB, and the forecast stops needing downloads

The `_desi_nx.csv` tables ARE the reduction of the randoms — 20.9 GB in, ~10 KB
out. They were unobtainable on a fresh machine only because they sat in
`~/data`. Committed to `data/dr1/`:

| | size |
|---|---|
| `{tracer}_nz_slices.csv` (7) | n(z) shape |
| `{tracer}_desi_nx.csv` (6) | the randoms reduction |
| `desi_data.csv`, `desi_tracers.csv` | the `N_tracers` design box |
| **total** | **39 KB** |

`~/data/desi` still WINS when present; the vendored copies are a fallback
(`util._repo_fallback`, and a branch in `util.nz_slices_path`), so
`make_nz_slices.py --install` keeps taking effect and this box is unchanged.

`data/dr1/PROVENANCE.md` records what produced each file, sha256s, and the table
above — so the `NX` bias is not rediscovered.

Verified two ways: with `Path.home()` pointed at a nonexistent directory, all
seven `N_tracers` values and all n(z)/`desi_nx` tables resolve from the repo;
and with `~/data` present, `benchmark_desi.py` is bit-identical (0.062% / 0.121%).

The `N_tracers` box mattered most here: `util.ntracers` reads `desi_data.csv` /
`desi_tracers.csv`, so before this the pipeline's whole input axis was
unobtainable on a new machine.

### Still open

`LRG3_ELG1_desi_nx.csv` does not exist, so that bin still falls back to
`nbar_file`. It needs the `LRG+ELG` randoms (~3.3 GB, `--what randoms --nran 1`),
once, after which it is vendored like the rest and nobody needs randoms again.
That is the last thing keeping `nbar_file` alive.


## §80 — the repo owns the reference tables, and the `_desi_nx` recipe is recovered

§79 vendored the tables but left `~/data/desi` winning. That is two sources of
truth, which is how a machine silently disagrees with what is version-controlled.
Now the repo is the ONLY source, and — the harder half — every file in it is
reproducible by a committed script.

### Single source

`util.REPO_DATA_DIR` (override: `DESI_REF_DATA_DIR`) is the only place looked
at. Removed: the `~/data/desi/nz_slices` constant in `bao/core.py`, the
`~/data/desi/bao_{dataset}` lookups in `util.ntracers`, the `_repo_fallback`
helper, and `nz_slices_path`'s flat-layout branch (that existed only for the old
external layout). `make_nz_slices.py` and `make_lrg3_nz_slices.py` now write
into `data/{dataset}/nz_slices`, so regenerating produces a reviewable git diff
instead of silently changing a file outside the tree.

### `nz_slices`: 6 of 7 reproduce BYTE-IDENTICALLY

`make_nz_slices.py --out-dir <scratch>` then `cmp` against the committed files:
BGS, ELG2, LRG1, LRG2, LRG3, QSO all identical.

`LRG3_ELG1` does NOT, and the generator says why: `N_cat = 2,898,381` against
`N_dr1 = 1,876,187`, a 69.7% shape change. That table came from
`make_lrg3_nz_slices.py` reading the published `*_nz.txt` (final-survey sample),
not from the catalogues. Left alone rather than overwritten — only the SHAPE is
consumed (normalisation comes from `util.ntracers`), and which shape is right
for the BAO combined bin is a question, not a typo. Flagged, not fixed.

### `_desi_nx`: the recipe was not what it looked like

`make_desi_nx.py` is new. The obvious implementation — `WEIGHT`-weighted mean of
`NX` over randoms — reproduced the committed tables to only 4.8%, suspiciously
equal to §79's data-vs-randoms bias. Testing estimators against the committed
LRG2 table settled it:

```
WEIGHT * WEIGHT_FKP   0.071%   <- the recipe
unweighted            1.322%
harmonic              1.374%
WEIGHT alone          4.765%
```

The FKP factor is not a detail: Eq. (2.1)'s random density is `n_ran = S1 *
w_fkp`, so <NX> must carry the same weighting that appears in the z_eff weight.
And `S1` is a SUM, so it scales linearly with the file count — one random file
gives exactly 0.50063x the committed value, identifying nran=2.

Reproducible, not bit-exact: DESI's random files are independent realisations
and ours need not be the pair originally used. `--check` gives max|dNX|
0.06-0.10%, max|dS1| ~0.3%, and the z_eff that results lands within 0.02% of the
committed tables (LRG1 -0.101% -> -0.084%, LRG2 -0.029% -> -0.020%, LRG3
-0.055% -> -0.060% vs DESI 2024 V Table 1). Recorded in PROVENANCE.md so the
next person does not re-derive it.

This was the reproducibility hole: before §80 the six tables could not be
rebuilt by anything in the repo, and the recipe existed only in a scratch script
from §51-53 that was never committed.

### Correction: three lookups still read `~/data`

The claim that the repo was the only source was wrong when first made. A
`Path.home()` sweep found FOUR copies of the N_tracers lookup: `util.ntracers`
plus private `_get_ntracers` in `bao/mcmc.py`, `bao/desi_reference.py` and
`bao/config_space.py`, each reading `desi_data.csv` straight from `~/data`. All
three would have failed on a fresh checkout while `util.ntracers` worked.

Verified identical on all six DR1 bins first, then pointed at `util.ntracers`.
None of them handled the `components` route either (`LRG3` via
`desi_tracers.csv`), so the consolidation removes a latent divergence as well as
the portability break.

What legitimately still references `~/data`: the bulk products that are NOT
vendored -- `CAT_DIR` in the two generators (catalogues and randoms),
`_DR1_DIR`/`_LIK_DIR` for the `.h5` bundles, `nz_data` for the published
`*_nz.txt`, and `init_desi_data.py`'s own destination. Those are inputs to
regeneration and validation, not things the forecast reads.

Re-verified with `Path.home()` pointed at a nonexistent directory: all six
`_get_ntracers` values, the `components` route, and the n(z) tables resolve.

### Deferred

The physical `~/data/desi/nz_slices/*.csv` files are no longer read by anything,
but deleting them is held until the §72 sweep finishes — those 24 processes hold
the pre-§80 code in memory. `rm -rf ~/data/desi/nz_slices` after that.

`LRG3_ELG1_desi_nx.csv` still does not exist; `make_desi_nx.py --tracers
LRG3_ELG1` will build it once the `LRG+ELG` randoms are fetched (~3.3 GB at
nran=1, ~6.6 GB at the nran=2 the other tables use). That is the last thing
keeping `nbar_file` alive.


## §81 — LRG3_ELG1: the n(z) was the last final-survey table, and the vendored files were never committed

### The `.gitignore` bug — §79/§80's vendoring did not actually ship

`.gitignore` carries `*.csv`, so `git add -A` silently skipped every vendored
table. Only `PROVENANCE.md` was committed. A fresh clone would have had NO n(z)
tables and NO `N_tracers` box.

The fresh-machine test in §79 passed anyway, because it mocked `Path.home()`
while the files sat in the working tree as untracked. It verified the RESOLUTION
LOGIC and not that anything ships. `git ls-files data/` was the check that
mattered and it was not run.

Fixed with a `!data/**/*.csv` negation (plus `data/**/*.bak` to keep
`--install`'s backups out). 16 files now tracked, confirmed by checking out the
index into a clean directory.

### LRG3_ELG1's n(z) was still the final-survey shape

The other six regenerate byte-identically from the DR1 catalogues, i.e. they had
already been rebuilt. LRG3_ELG1 had not: it still came from
`make_lrg3_nz_slices.py` reading the published `*_nz.txt`, which describes the
FINAL-SURVEY sample. It was the last table carrying the §62 problem, and the
only one where BAO and full shape were on different footing.

The 69.7% "shape change" that made this look risky is real but is the fix, not
the damage — monotonic across the bin, 1.253 at z=0.81 to 0.738 at z=1.09.

**What the diagnostic settled.** The combined catalogue looked like a different
sample (2,898,381 weighted vs `util.ntracers`' 1,876,187). It is not:

```
LRG+ELG_LOPnotqso   raw N 1,876,187   sum(WEIGHT) 2,898,381   <W> 1.545
LRG                 raw N   859,822   sum(WEIGHT)   861,324   <W> 1.002
ELG_LOPnotqso       raw N 1,016,365   sum(WEIGHT)   986,954   <W> 0.971

combined raw N == LRG raw + ELG raw == 1,876,187 exactly
TARGETIDs in combined but not in the separate pair: 0   (and 0 the other way)
```

Identical objects. `util.ntracers` is exactly the combined catalogue's raw
count, so the normalisation was never inconsistent — the combined sample simply
carries its own weight scheme (<W> = 1.545), which is what DESI's BAO
measurement for this bin uses. So the combined catalogue's WEIGHT-weighted shape
is the right one, and `make_nz_slices.py` already computes exactly that.

Rebuilt. z_eff for the bin, at the DESI fiducial, both shapes on identical
footing:

```
OLD (published *_nz.txt, final-survey)   0.9537   +2.549% vs DESI's 0.930
NEW (DR1 LRG+ELG catalogue)              0.9483   +1.970%
```

Better, and still far off the <=0.12% every other bin reaches — because
LRG3_ELG1 is the one tracer with no `_desi_nx.csv`, so `_desi_nz_geometry` falls
back to `nbar_file`, the pre-§53 convention that runs high. Closing that is
predicted to take it to ~0.1%; that prediction is the test.

### `nersc_make_desi_nx.py`

The missing table needs the `LRG+ELG` randoms, 6.6 GB, and repeated HTTPS
resumes truncated (the files are 1-2 GB each and `curl -C -` kept returning
short; the size guard deleted them rather than leaving them to look complete).
Since the randoms already live on CFS, the reduction belongs there: 6.6 GB of
reading turned into 5 KB of transfer.

Self-contained by design — no repo imports, no desilike, no cosmoprimo, one file
to copy. It accumulates with `np.bincount` per file rather than concatenating,
so it never holds more than one catalogue.

**Validated before it touches CFS**: it carries an LRG2 entry purely so it can
be run against a tracer that already has a committed table. Against local LRG
randoms it gives max|dNX| 0.055%, max|dS1| 0.279% — digit-identical to
`make_desi_nx.py --check`, so the two implementations agree.

### Open

Run it on NERSC for LRG3_ELG1, drop the CSV into `data/dr1/nz_slices/`, and
re-check the bin's z_eff against the ~0.1% prediction. That removes the last
`nbar_file` fallback in the pipeline.


## §82 — DESI document the combined bin, and it is not a single-pivot sample

Answering "is this in the papers?" — yes, and it changes the diagnosis from
"unexplained residual" to "structurally wrong model for this bin".

### The source

*Combined tracer analysis for DESI 2024 BAO*, arXiv:2508.05467:

  - the two samples are **concatenated with inverse-variance weights**, each
    galaxy weighted by its linear bias: `W_t = b_t * w_t * w_FKP_eff` (Eq 4.14a);
  - `w_FKP_eff(z, n_tile) = 1 / [1 + n_bar_eff(z) <C_assign>(n_tile) P0]` (Eq 4.13);
  - **`P0 = 6000` h^-3 Mpc^3 for LRG+ELG**, chosen for a mean effective bias
    `b_eff = 1.6`.

Two independent confirmations from the catalogue itself: `<WEIGHT> = 1.545`
against the paper's `b_eff = 1.6`, and the combined raw N equals LRG raw + ELG
raw exactly (§81).

### Why adopting P0 = 6000 naively makes it WORSE

Eq 4.13 multiplies P0 by `n_bar_eff`, a BIAS-WEIGHTED effective density, not the
raw `NX` our tables carry. Pairing DESI's pivot with our density mixes two
conventions:

```
P0     z_eff    err % vs DESI 0.930
10000  0.9236   -0.694   current tracers.yaml (the LRG value)
 6000  0.9202   -1.054   DESI's Eq 4.13 pivot, wrong density
```

The single-pivot equivalent is `b_eff^2 * P0` ~ 1.545^2 * 6000 ~ 14300, which is
why back-solving `(1/WEIGHT_FKP - 1)/NX` on the randoms gives 13102. That
correction helps but only by a third: 14322 -> -0.478%.

### The measurement that ends it: the pivot is z-DEPENDENT

Per-slice, back-solved from DESI's own `WEIGHT_FKP`:

```
z=0.81   P0_eff 11335   <W> 1.821
z=0.93   P0_eff 13758   <W> 1.703
z=1.09   P0_eff 18679   <W> 1.513
                 low-z end 11549 -> high-z end 15590 = 1.35x
```

Monotonic, 65% across the bin, with `<W>` falling in step — the LRG-dominated
low-z end giving way to the ELG-dominated high-z end. `tracers.yaml`'s
`fkp_p0` is one scalar per tracer and cannot represent this at ANY value; 10000
is in fact below the entire measured range.

A z-dependent weighting error does not cancel in a z-weighted ratio, which is
exactly why -0.694% survives here while every single-tracer bin sits at
0.013-0.121%.

**Not fixed by tuning.** P0 ~ 50000 would land z_eff on 0.930, and that number
means nothing — it is outside the measured range and chosen to fit. Compare the
LRG control, where the same back-solve returns exactly 10000.0 +- 0.0 and the
yaml value is simply right.

### The fix worth making

Stop modelling `w_fkp` from a pivot for this bin and carry DESI's own weights:
add a `w_fkp_mean` column (the `WEIGHT`-weighted mean of `WEIGHT_FKP` per slice)
to the `_desi_nx` tables, and use it in `_desi_z_eff_from_nz` when present. That
removes `fkp_p0` from the z_eff path entirely wherever the column exists, for
combined and single tracers alike, and it is one extra `bincount` in both
`make_desi_nx.py` and `nersc_make_desi_nx.py`.

Cost: re-running the reductions (a second NERSC run for LRG3_ELG1). Not done
here — it changes z_eff for every bin, so it wants to land deliberately rather
than at the end of a long session.

### Note on scope

`fkp_p0` for LRG3_ELG1 is left at 10000. It is wrong, but every candidate
replacement is also wrong, and the one defensible number (the FKP-weighted
effective, 13102) buys 0.2% on a BAO-only bin while making the yaml look
authoritative about something that is not a constant.


## §83 — per-slice FKP pivot from DESI's own weights

§82's fix, built. The `_desi_nx` tables gain two columns and `fkp_p0` leaves the
z_eff path wherever they are present.

```
w_fkp_mean   WEIGHT-weighted mean of DESI's WEIGHT_FKP per slice (audit)
p0_eff       the pivot that weight implies, back-solved PER OBJECT as
             <(1/WEIGHT_FKP - 1)/NX>_WEIGHT, then averaged
```

### Why a pivot and not the weight itself

The obvious move — store `w_fkp` and use it directly — would have been wrong.
`N_tracers` enters z_eff ONLY through `w_fkp = 1/(1 + nbar*alpha(N)*P0)` (§53).
Freezing `w_fkp` at DR1's density makes z_eff N-INDEPENDENT and silently
flattens the design axis, which is the one thing this pipeline exists to vary.

Storing the pivot instead keeps the N-scaling and still reproduces DESI's weight
exactly at `alpha = 1`. `bao/core._desi_z_eff_from_nz` now uses the per-slice
`p0_eff` when the column exists and the scalar `tracers.yaml` value when it does
not, so pre-§83 tables keep working.

Back-solved PER OBJECT, not from slice means: `1/(1+nP)` is convex, so averaging
first imports the Jensen bias §49 measured at 6.5%.

### It is a no-op for single-tracer bins, by construction

Regenerating LRG1/LRG2/LRG3 gives `p0_eff = 10000.00 .. 10000.00` — exactly the
yaml value, zero spread, every slice. The generators print the ratio and label
it `(constant -> single-tracer)` vs `(MIXED, no scalar pivot works)`, so the
distinction is visible at generation time rather than inferred later.

`benchmark_desi.py` after the change: **mean |err| 0.059%, max 0.121%** (was
0.062%). The small improvement is not the pivot — it is LRG1/2/3 being
regenerated from our random pair rather than DESI's original one (LRG1 -0.101 ->
-0.084, LRG2 -0.029 -> -0.020, LRG3 -0.055 -> -0.060).

### Generators

`make_desi_nx.py` (local randoms) and `nersc_make_desi_nx.py` (CFS) both emit
the columns and stay digit-identical to each other.

`nersc_make_desi_nx.py` now covers all seven bins and takes `--slices-dir`
rather than embedding edges. Embedding would have meant transcribing QSO's 65
slice edges by hand, and a silent mismatch there sends the bin down the
`nbar_file` fallback via `_desi_nz_geometry`'s length check — a failure mode
that reports nothing.

### Still to run

BGS, ELG2, QSO and LRG3_ELG1 have no local randoms, so their tables still lack
the columns and still use the scalar pivot. LRG3_ELG1 remains at -0.694% until
its table is regenerated — that bin is the entire point of the change.


## §84 — correction to §83: the pivot must be slice-CALIBRATED, not back-solved per object

§83 chose the wrong estimator, and the NERSC tables exposed it immediately.

### What the four regenerated tables showed

`p0_eff` back-solved from DESI's own `WEIGHT_FKP`, all seven bins:

```
BGS        7000.0 ..  7000.0   ratio 1.000   yaml  7000   constant
LRG1      10000.0 .. 10000.0   ratio 1.000   yaml 10000   constant
LRG2      10000.0 .. 10000.0   ratio 1.000   yaml 10000   constant
LRG3      10000.0 .. 10000.0   ratio 1.000   yaml 10000   constant
ELG2       4000.0 ..  4000.0   ratio 1.000   yaml  4000   constant
QSO        6000.0 ..  6000.0   ratio 1.000   yaml  6000   constant
LRG3_ELG1  11299   .. 19501    ratio 1.726   yaml 10000   MIXED
```

Six independent confirmations that the method is sound and every single-tracer
yaml pivot is exactly right — DESI's weights back-solve to the Eq. (8.4) values
with zero spread. And LRG3_ELG1 mixed at 1.73x, close to the 1.65x predicted
from the NGC-only file.

### But using it made LRG3_ELG1 WORSE

```
                       LRG3_ELG1   mean |err|    max
scalar yaml pivot        -0.694%     0.165%     0.694%
per-object p0_eff (S83)  -2.370%     0.444%     2.370%
DESI's own <w_fkp>       -0.077%     0.062%     0.125%
```

**Why.** `nbar_desi_nx` is a `WEIGHT*WEIGHT_FKP`-weighted mean; a per-object
`p0_eff` is a `WEIGHT`-weighted mean. In a MIXED bin `NX` and `P0` are
correlated within the slice (LRG objects carry one pair, ELG another), so

    1 / (1 + <NX><P0>)  !=  < 1 / (1 + NX P0) >

and combining the two averages is not the weight DESI applied. §83's Jensen
argument was about a real effect but pointed at the wrong estimator: the fix is
not to avoid averaging `1/(1+nP)`, it is to CALIBRATE the pivot so the slice
reproduces DESI's own mean weight.

### The correct form

    p0 = (1/<w_fkp> - 1) / <NX>          both already in the tables

Exact at alpha = 1 by construction, and still a pivot, so `N_tracers` keeps
entering through `w_fkp = 1/(1 + nbar*alpha(N)*P0)` and the design axis survives
(§53). For single-tracer bins it returns the yaml pivot exactly — ratio 1.000,
so no Jensen penalty arises there at all, because `w_fkp` is then a
deterministic function of `NX`.

No regeneration needed: `w_fkp_mean` and `nbar_desi_nx` were already stored, so
this is a change in `bao/core._desi_nz_geometry` only. The `p0_eff` column stays
as an audit of the raw back-solve and is NOT what the pipeline reads.

### Result — all six DR1 BAO bins

```
BGS        0.2954   +0.125          LRG3_ELG1  0.9293   -0.077
LRG1       0.5096   -0.084          ELG2       1.3167   -0.025
LRG2       0.7059   -0.020          QSO        1.4904   -0.042

mean |err| 0.062%   max 0.125%
```

LRG3_ELG1 goes +2.549% (final-survey n(z), nbar_file) -> +1.970% (DR1 n(z),
nbar_file) -> -0.694% (NX, scalar pivot) -> **-0.077%**, in line with every
other bin for the first time.

N-span across [0.5, 1.5] x N_dr1 is nonzero on every bin (BGS +0.56%, LRG3_ELG1
+0.98%, ELG2 +0.98%, QSO +0.10%, LRG1/LRG2 -0.03%), confirming the design axis
still moves z_eff rather than having been frozen out.

`benchmark_desi.py` (full-shape bins): mean 0.059%, max 0.125%.


## §85 — the covariance moves onto DESI's NX, except where NX is the wrong quantity

Until now z_eff used DESI's `NX` while the covariance built its own density as
`N_tracers * frac / V_shell` — one sample described two ways. New
`bao_core.cov_nbar_per_slice` is the single definition, used by both
`build_bao_likelihood` and `build_shapefit_likelihood` (one helper, not a fourth
copy of the lookup).

### Measured first, wired second

Density change per tracer, V-weighted mean:

```
BGS   1.014   LRG1  1.003   LRG2  1.020   LRG3  1.017   QSO 1.003
ELG2  1.173
LRG3_ELG1  0.558     <- would raise 1/n by 1.79x
```

Single-tracer bins agree to 0.3-2%: after the §54 footprint fix the two
definitions had already converged, so this is mostly a consistency fix. ELG2's
17% is the one real number, and it goes the way §54 predicted — that entry
measured our ELG2 density at 0.802 of DESI's FKP^2-weighted <NX>, i.e. 20% low.

Effect on sigma. **These were first measured with KAISER, which was a poor
choice** -- Kaiser under-reports sigma by 1.6-2.1x and the whole question is
about sigma. Redone on REPT (production) in §86; both are kept because the
relative shift is close between them, but only the REPT row should be quoted.

```
KAISER            LRG2      LRG3      ELG2
sigma_qiso       -1.32%    -1.94%   -12.55%
sigma_qap        -1.14%    -1.72%   -11.22%
sigma_f_sigmar   -0.93%    -1.41%   -10.16%
sigma_m          -0.67%    -1.05%    -8.22%

REPT              LRG2                ELG2
sigma_qiso       -0.96%              -11.67%
sigma_qap        -0.76%              -10.37%
sigma_f_sigmar   -0.64%               -8.98%
sigma_m          -0.29%               -5.33%
```

### LRG3_ELG1 is excluded, and not as a convenience

For a COMBINED catalogue `NX` is each object's PARENT-sample density — which is
exactly right for that object's own FKP weight, and wrong for the total density
of the merged sample. The slice mean is then a weighted average of the parents
rather than their sum. The old value confirms which is which:

```
N*frac/V     4.28e-4  ~  1.99e-4 (LRG3 alone) + 2.3e-4 (ELG1)     a SUM
<NX>         2.39e-4                                              between them
```

So the bin keeps `N*frac/V`, and the helper says `N*frac/V (mixed bin)` rather
than falling back silently — a quiet fallback here is the §58 failure mode.

Gated on §84's `p0_eff` signature (pivot not constant => mixed sample) rather
than on the tracer name, so a future combined bin is handled without anyone
remembering to special-case it.

### Not migrated

`fkp_analytic_cov.load_nz_slices` (the config-space xi path) still uses
`N*frac/V`. Moving it means `fkp_analytic_cov` importing `bao/core`, which
re-creates the bare-`import core` collision §77 had to design around — it needs
a different plumbing route and it is a third path, separate from the two the
emulator trains on.

### Regeneration

This changes every covar sigma, so it must land with the golden + v2
regeneration alongside §58, §76 and §77 — one pass, not four.


## §86 — the sigma deficit does not track n-bar, so §85 stands

§85 raised ELG2's density 17% and tightened its sigma, which moves it AWAY from
DESI. If the sigma deficit were a density artefact that would be evidence
against §85, so it needed testing rather than asserting.

### The scan (REPT, all six full-shape bins, at DESI's MAP)

P/D = ours / DESI's published, so >1 is conservative and <1 optimistic:

```
tracer   z_eff   PD_qiso  PD_qap   PD_m     n-bar range (e-4)
BGS      0.295    0.628    0.975   0.681     3.0 - 3.7
LRG1     0.509    1.118    1.147   1.206     3.6 - 3.8
LRG2     0.706    0.908    0.961   0.977     3.5 - 4.0
LRG3     0.918    0.745    0.733   0.807     0.5 - 3.9
ELG2     1.316    0.602    0.552   0.879     0.95 - 2.2
QSO      1.489    0.778    0.808   0.944     0.21 - 0.31
```

**It does not track n-bar.** Two independent disproofs:

  - LRG1 and LRG2 have near-identical densities (3.6-3.8 vs 3.5-4.0e-4) and
    differ by ~20% in P/D (1.12 vs 0.91). Same density, different deficit.
  - QSO's density is 10x below ELG2's yet it agrees BETTER (0.78-0.94 vs
    0.55-0.88). A shot-noise-driven deficit would run the other way.

So §85 is orthogonal to the deficit and stands. It is a correctness fix on its
own terms -- DESI's own density definition, independently corroborated by §54's
0.802 ELG2 ratio -- and ELG2's 12% shift is the consequence of repairing a real
17% density error, not evidence against it.

### Two things the scan turned up that were not being looked for

**LRG1 OVER-predicts** (P/D 1.12-1.21): our forecast sigma is LARGER than DESI
achieved, where every other bin is optimistic. This contradicts the "uniform
~23% under-prediction" carried over from the BAO-era note
(`project_fisher_vs_desi_current_sigmas`), which is now wrong for full shape in
both magnitude and sign.

**The spread is per-TARGET, not per-tracer.** BGS is 0.628 on `qiso` and 0.975
on `qap`; ELG2 is 0.552 on `qap` and 0.879 on `m`. No single scalar systematic
inflation can produce that pattern, which points at the theory/nuisance
treatment or DESI's per-tracer systematic budget rather than anything n-bar
shaped.

### Correction to §85's record

§85 quoted Kaiser sigma deltas without labelling them, and Kaiser was the wrong
tool for a sigma question (it under-reports by 1.6-2.1x). Redone on REPT: the
relative shifts are close (ELG2 -12.55% -> -11.67% on qiso), so §85's conclusion
is unaffected, but the absolute P/D that Kaiser implied (~0.34-0.53) was badly
misleading -- REPT puts LRG2 at 0.91-0.98, essentially at DESI. §85's entry now
carries both rows, labelled.

### `plot_nz.py`

Plots n(z) per tracer bin as the pipeline consumes it -- via
`cov_nbar_per_slice`, not the raw columns, so the §85 NX/`N*frac/V` split is
visible. Steps rather than lines, because the profile is piecewise-constant and
a smooth curve would imply an interpolation nothing performs. `--n-factor`
redraws at any multiple of DR1 to see the design axis move.


## §87 — LRG3_ELG1 folded into the framework: `nbar_total`, and a correction to §85

§85 kept `N*frac/V` for the combined bin and called the alternative a 0.3%
uniformity gain. **That was wrong**, and the number was wrong for a specific
reason worth recording: 0.3% was a MEAN over slices. Per slice the two differ by
-8% to +24%, a 34.9% spread, crossing at z ~ 0.91 -- which is why the mean
looked like agreement.

```
z       NX sum      N*frac/V    ratio    FKP weight change
0.810   6.064e-04   6.583e-04   0.921        +7.35%
0.910   5.195e-04   5.196e-04   1.000        +0.01%
1.090   2.687e-04   2.163e-04   1.242       -14.21%
```

A z-DEPENDENT weighting error, which is the class that does not cancel in a
z-weighted quantity -- the same lesson §82 taught with the pivot. Quoting an
aggregate as if it constrained the shape is the error to avoid repeating.

### Which one is wrong, and why

`N*frac/V` takes its shape from `slice_fraction`, which `make_nz_slices.py`
computes as the **WEIGHT-weighted** galaxy fraction. For the combined catalogue
those weights carry DESI's bias factor (<W> = 1.545, §81), so the profile is
BIAS-weighted, not a number-density shape. LRG (b~2) dominates the low-z end and
ELG (b~1.3) the high-z end, which tilts it exactly as the ratio trends: too high
at low z, too low at high z.

### The data was already local

DESI's combined randoms carry `WEIGHT_RF`/`WEIGHT_SN`, ELG-specific imaging
weights that are finite for ELG rows and NaN for LRG rows. Verified on
LRG+ELG_LOPnotqso: the finite set spans z 0.800-1.600 and the NaN set
0.400-1.100, matching the two parents exactly. So no NERSC run and no download
were needed to separate them -- the combined randoms were sufficient all along.

Cross-check: the LRG half extracted this way reproduces the independently-built
`LRG3` table to 0.99 (mean) at matched cap balance. The 3.5% seen first was an
artefact of pooling 1 NGC file against the reference's 2 -- caps differ enough in
density to shift a weighted mean. Matching them took it to 0.9911.

### `nbar_total`

New column in `{tracer}_desi_nx.csv`: the total density, summed over parent
populations. Identical to `nbar_desi_nx` for a single-parent bin (verified:
ratio 1.0000-1.0000 on all six), 1.47-2.00x for LRG3_ELG1.

`nbar_desi_nx` is unchanged and still what z_eff uses -- the FKP-weighted mean
across the merged sample is the RIGHT quantity there, since the calibrated pivot
reproduces DESI's own `w_fkp` from it (-0.077%). The covariance needs a
different thing: how many objects are actually present. Two quantities, two
columns, rather than one column doing both jobs badly.

`cov_nbar_per_slice` now reads `nbar_total` for every bin, so the §85 mixed-bin
branch is gone -- one code path. The `p0_eff` MIXED test survives only as a guard
for tables predating this entry.

### Verification

  - all seven tables regenerate at **0.000%** on every pre-existing column,
    including the four built on NERSC -- so the local and NERSC generators are
    bit-identical, closing §80's reproducibility hole;
  - z_eff unchanged: mean 0.062%, max 0.125%, LRG3_ELG1 still -0.077%;
  - covariance density now `NX total` on all seven, with LRG3_ELG1 shifting
    0.921-1.244 against the old value, matching the independent measurement.

### Note

The full DR1 random set (22 GB, nran=2, all five parent catalogues) is now local,
which is what made this a ten-minute loop rather than a NERSC round-trip. The
reduction definition changed four times today (`w_fkp_mean`, `p0_eff`,
`nbar_total`, plus §84's estimator fix); that is the argument for holding the
randoms rather than fetching per-change.

## §88 — ELG1 gets a curve: parent decomposition of the combined bin

Asked why the n(z) plot has no ELG1, the honest first answer was "it is not an
analysis bin" -- DR1 fits 0.8<z<1.1 as the combined `LRG3_ELG1` and
`tracers.yaml` has no `ELG1` entry, so nothing can call `cov_nbar_per_slice` for
it. That is an explanation, not a defence of the plot: §87's `WEIGHT_RF` split
already separates the two populations, so ELG1's n(z) was one mask away.

`make_desi_nx.PARENT` adds parent pseudo-tracers that borrow the combined bin's
catalogue and slice edges and keep one population: `ELG1` (tag 1, vendored) and
`LRG3p` (tag 0, on demand). `plot_nz.py` draws parents dotted, scaled by the
same alpha(N) the combined bin got -- recovered from the bin rather than
recomputed, so the decomposition keeps summing at any `--n-factor`.

### Verification -- and it validates §87 rather than merely illustrating it

Each parent also lives in a standalone catalogue, which makes the split
falsifiable against files it was not built from:

  - LRG half vs `LRG`, ELG half vs `ELG_LOPnotqso` over 0.8<z<1.1: unweighted
    `<NX>` and row counts agree at **0.00000000**. The split recovers the
    populations exactly -- so §87's `nbar_total` sums the right two things;
  - parents sum to `nbar_total` at 0.000000%;
  - ELG1 carries 35.4% of the combined bin at z=0.81 rising to 81.8% at z=1.09,
    which is the LRG-to-ELG handover §83 measured through the pivot.

Two differences appeared and were chased down rather than tolerated:

  - `S1` ratio is a constant 1.9900 (LRG) / 1.6176 (ELG) between combined and
    standalone. Identical rows cannot have different weight sums unless `WEIGHT`
    differs: the combined catalogue carries Eq. (4.14a)'s per-tracer bias `b_t`.
    We inherit it, which is *why* LRG3_ELG1's z_eff lands at -0.077%;
  - the LRG half's `nbar_desi_nx` sits up to 2.1% below `LRG3_desi_nx.csv`,
    entirely from FKP re-weighting: the combined file's `WEIGHT_FKP` uses the
    combined n_eff (Eq. 4.13, P0=6000), so the same LRG rows back-solve to
    11298->51652 across the bin instead of the flat 10000 they carry in the LRG
    file. Same objects, different weights, both tables internally consistent.
    They are not interchangeable, which is why no code substitutes one for the
    other.

### Documentation debt cleared

`data/dr1/PROVENANCE.md` still carried a "Known gap: `LRG3_ELG1_desi_nx.csv`
does not exist" section -- stale since §81 -- claimed `~/data/desi` "still wins
when present" when util.py:214 deliberately removed that path, and quoted
regeneration as non-bit-exact at 0.06-0.10%. All three corrected, checksums
refreshed to 17 entries.

Nothing here changes a forecast number: no analysis bin's density moved, and
`ELG1_desi_nx.csv` has no consumer outside the plot.

## §93 — MCMC relaunched against §92, and it will stop short of the tau criterion

The §72 sweep was killed at 8-9k/20k iterations and archived
(`logs/archive_f1a503c/`, 24 partials + the provisional Fisher-vs-MCMC harvest).
It was running commit f1a503c, which predates §73-§92 -- the whole n(z) rework --
so its sigma no longer matches the pipeline. Relaunched at §92: 6 tracers x 4
seeds, rept, dr1_map, ceiling 20000, burn 0.4, detached via setsid so it
survives disconnection.

**It will not converge before the ceiling, and that is accepted.** Measured at
5-6k iterations:

```
tracer   acc     tau    x tau
BGS      0.169   499    12.0
LRG1     0.186   409    12.2
LRG2     0.172   399    12.5
LRG3     0.154   466    10.7
ELG2     0.162   451    11.1
QSO      0.164   446    11.2
```

emcee's stop needs i > 50*tau, i.e. 20000-25000 iterations, and the tau ESTIMATE
grows as the chain lengthens. Only LRG2 (50*tau = 19950) is nominally in reach.
A prior estimate of tau ~ 250, extrapolated from §63's "2500 iters at 9-12 tau",
was wrong by ~2x; the acceptance of 0.38-0.40 quoted at launch was from
iterations 10-50, before the sampler equilibrated. The settled value of 0.15-0.19
is below emcee's comfortable 0.2-0.5 band and is what drives tau this high.

At the ceiling each chain carries ~32 x 12000 / 450 ~ 850 effective samples,
so ~2.4% statistical error per sigma -- about 2x the archived harvest, enough to
settle whether ELG2's Fisher/MCMC ratio of 1.50 on `m` is real. Results must be
reported as **~44 tau, NOT converged**, never as a passed convergence test.

The cheaper fix if this recurs is a move-set change (adding `DEMove` to the
default stretch move), which is the standard remedy for poor acceptance in 10+
dimensions. Not done here: it is a code change plus a restart, and the run is
already usable for the question it was launched to answer.


## §94 — the σ gap splits: the covariance carries the STRUCTURE, not the offset

The scorecard against DESI's published ShapeFit σ sits at median 0.822, mean
|1−r| 0.202, range 0.53–1.19 (REPT, six bins, four targets). The §93 MCMC
harvest moved that 5–15% uniformly and left the tracer-to-tracer pattern
untouched — LRG1 >1 in every panel, ELG2 ~0.6, BGS ~0.7 under both estimators.
An estimator swap that does not move the structure says the structure is not in
the estimator, so this entry goes after the likelihood.

Two candidates were raised and both were already closed in the record:

  - **the element-wise covariance comparison** (`--check cov`, `comparison_plots
    covmat/corrmat`) is §56's quarantine, and `comparison_plots covmat` is the
    4×4 *target* covariance anyway, not the data covariance;
  - **an ℓ=4 configuration mismatch** does not exist: §19's line-by-line audit
    against 2411.12021 §4.7/Table 4 has DESI *dropping* the hexadecapole ("it
    causes stronger prior weight effects") on the identical 0.02 < k < 0.20,
    Δk = 0.005 grid. The 240×240 covariance files ship ℓ=(0,2,4) because that
    is the file's grid, not the fit's. **And the sign runs the wrong way**: ℓ=4
    in *their* fit tightens *them*, pushing ours/DESI above 1, so it could only
    ever deepen a deficit, never explain one. Same argument is why
    `desi_reference` compares against `sf` and not the tighter `sf_bao`.

What had never been made current is `--check sigma` — DESI's covariance
substituted into our Fisher with theory, derivatives and marginalization held
fixed. §56 quotes 0.56–0.86 for it, but that is §45-era and on the Kaiser path,
which §86 showed under-reports by 1.6–2.1×.

### First: `--check sigma` silently ignored `--theory`

`main` called `check_sigma(tracers, args.rotated, args.thetacut)`, the function
had no `theory` parameter, and `our_forecast` defaults to `theory="kaiser"`. So
`--check sigma --theory rept` **ran Kaiser**, and its ratios could not legally
be combined with `--check compressed`'s REPT ones — precisely the mistake §86
recorded and corrected for §85. The first draft of this entry did exactly that,
mixing a Kaiser swap ratio into a REPT scorecard; it was caught because the
template numbers below refused to reconcile with it.

Fixed: `theory` threaded through `check_sigma`, defaulted to `rept`, echoed in
the header line, with the trap documented at the function. **Every number in
this entry is REPT throughout.** The Kaiser-era swap ratios (1.08–1.43) should
not be quoted; the REPT ones are 1.12–1.60.

### Our covariance is not uniformly too small

Ratio = ours / ours-with-DESI's-covariance; >1 means our covariance is looser.

```
tracer    qiso     qap     fsr       m
BGS      1.209   1.268   1.199   1.122
LRG1     1.502   1.551   1.430   1.402
LRG2     1.429   1.604   1.404   1.336
LRG3     1.361   1.440   1.285   1.321
ELG2     0.826   0.856   0.830   0.927
QSO      0.986   0.961   0.940   0.983
```

Looser by 12–60% on four bins, tighter by 7–17% on two. **There is no scalar
here**, so the BAO-side prior — analytic Gaussian ξ-covariance at 0.66–0.88 of
DESI's (`project_gaussian_xi_cov_findings`) — does not carry over to full shape.
That interval maps to 0.81–0.94 in σ (σ ∝ √C) and appeared to bracket the 0.854
centre; on this evidence that was a one-number coincidence and should not be
cited for shapefit again.

### But it carries the per-tracer structure

Per-tracer means of ours/DESI-published, before and after the swap:

```
tracer   our cov   DESI cov
BGS        0.765      0.636
LRG1       1.103      0.751
LRG2       0.931      0.648
LRG3       0.764      0.567
ELG2       0.639      0.738
QSO        0.791      0.816
```

Per-tracer scatter falls 44% (sd 0.162 → 0.091) and the range collapses from
×1.73 to ×1.44. **LRG1's over-prediction disappears** — the anomaly §86 flagged
and could not attribute is gone the moment the covariance is held common.
Spearman between the swap ratio and the published-σ ratio is +0.83 on qiso and
+0.94 on f_sigmar (n=6: p = 0.042 and 0.005); qap and m give +0.60 and +0.54 and
are not individually significant.

So §86's "the spread is per-TARGET, not per-tracer, which no single scalar
inflation can produce" stands as written, and this identifies what does produce
it: not a scalar, but the per-tracer, per-target difference between our analytic
covariance and DESI's EZmock one.

### And the offset gets WORSE, which is the useful part

Median 0.822 → 0.691, mean |1−r| 0.202 → 0.307, sd 0.180 → 0.122. The two
effects were partially cancelling. What remains is a near-uniform ~31%
optimism that the covariance does not touch, and §93's MCMC bounds the
Fisher-at-truth-vs-posterior share of it at 5–15%.

### §56's quarantine, partially lifted

§56 said the element-level comparison is unusable until the covariance files'
normalization is settled, and that settling it needs "an independent handle on
the mock covariance's units". This is one. The published-σ ratios never touch
DESI's covariance file — they are our covariance against Appendix A — and the
swap ratios are built entirely from it. A per-tracer normalization error would
make the two uncorrelated; they correlate at +0.83/+0.94.

**This lifts assumption (1) in its per-tracer form only.** A single global factor
common to all six files shifts every swap ratio together and leaves the
correlation intact, so the absolute level remains unverified and §56's ban on
using the element-wise ratio as a target still holds.


## §95 — the 3 zeroed systematic templates cost ~1%, not 15%: candidate closed

§19 and `compare_to_desi.py:483` flag that the window extraction drops the three
systematic-template columns DESI marginalizes over, "which makes the result
mildly optimistic". After §94 put the residual on the theory/derivative side —
uniform across tracers, covariance controlled — this was the leading named
candidate. It is now measured, and it is not the answer.

### Method: analytic marginalization, no Fisher surgery

The bundle's window is (72, 1050) = ℓ(0,2,4)×349 **+ 3**. Those three are
`window/theory/rotation` (2) and `window/theory/photo` (1), each centred at zero
with an explicit Gaussian `prior_variance` in the HDF5 attrs — e.g. LRG2 carries
`[722888.7, 2222.3]` and `[0.04]`. Rotation column 0 acts on the monopole only,
column 1 on the quadrupole only; the photo column is identically zero for all
four LRG/BGS bins and live only for ELG2 and QSO.

A Gaussian prior N(0, s²) on an amplitude entering the model linearly as a·E is
exactly equivalent to inflating the data covariance by s²·EEᵀ. So the cost goes
straight through the existing `cov_override` path:

```
C_eff = C + Σ_i prior_var_i · E_i E_iᵀ
```

No derivatives, no desilike fork, and directly comparable to §94's swap. Rows
are matched on k **edges** via the same `_select_rows` the covariance path uses.

### It is negligible everywhere except ELG2

σ inflation from adding the templates, on top of DESI's covariance:

```
tracer    qiso     qap     fsr       m
BGS      1.034   1.008   1.034   1.004
LRG1     1.000   1.001   1.001   1.001
LRG2     1.020   1.019   1.007   1.002
LRG3     1.001   1.015   1.011   1.005
ELG2     1.006   1.027   1.082   1.183
QSO      1.001   1.009   1.005   1.013
```

Aggregate against DESI published: median 0.691 → 0.699, mean |1−r| 0.307 →
0.302. **~1% of a ~31% gap.** The candidate is closed.

**Why it is small despite a large covariance inflation.** The added variance is
not small — `diag(inflation)/diag(C)` has a median of 0.03–1.23 depending on
tracer and a max of 139. But it lives in two or three directions out of 72, and
those directions are smooth broadband shapes acting on P0 and P2 separately —
which is very close to the subspace `alpha0p`, `alpha2p`, `sn0p`, `sn2p`
already span. Those four are *already* Schur-marginalized (§19), so the
templates are nearly redundant with freedom the forecast has had all along.
This is a case where a big number in the covariance buys almost nothing in the
marginal.

**ELG2 is the exception and overshoots.** Its `m` goes 0.955 → 1.129 and its
`f_sigmar` 0.634 → 0.686. ELG2 and QSO are the two bins with all three
templates live, but only ELG2 responds at this level, so "the photo template is
live" is not on its own the explanation. Not chased here; flagged because it is
the one place these columns change a conclusion, and because an overshoot past
1 is worth understanding before the templates are adopted anywhere.

### What is left

Covariance (§94), model and nuisance basis (§19), fit configuration (§19),
n̄ (§86) and now the systematic templates are all excluded as the source of the
residual ~30% optimism. The post-hoc σ_sys route the BAO side uses is not
available: `~/data/desi/bao_dr1/likelihoods/` ships `bao-recon_stat-only` *and*
`bao-recon_syst`, which is what makes `--regen-syst` a measurement, but full
shape ships only `spectrum-poles-rotated_syst-hod`. There is nothing local to
difference, so quantifying DESI's full-shape systematic budget needs either a
stat-only product from CFS or the published decomposition.

The leading remaining candidate is **prior-volume / projection effects in
DESI's published 1D marginals**. Their σ come from MCMC posteriors in 11
dimensions with informative priors on b2, bs, α0, α2, SN0, SN2; ours come from a
Fisher at the truth, which by construction sees none of that broadening. §57 and
§63 tested projection effects on the `m` *correlation* deficit and found they do
not explain it — that is a different quantity from the 1D widths and does not
settle this. §93's MCMC is the right instrument and bounds the effect at 5–15%,
but it stopped at ~44τ rather than the 50τ criterion and its σ(m) is explicitly
untrustworthy, so it does not close the question either. Converging §93, or
rerunning it with the `DEMove` set §93 recommends, is the next test that could.


## §96 — `--check cov` now runs REPT, so every historical covariance ratio moved

§94 fixed `--theory` never reaching `check_sigma`. The same commit fixed
`check_cov`, which was worse: it never took a `theory` argument at all, so it
had *always* run on `our_forecast`'s `theory="kaiser"` default regardless of
what the CLI was given. Both now default to `rept`.

**Consequence: the covariance ratios recorded in §44, §45, §45a and §55 cannot
be reproduced on HEAD.** They are not wrong for their time and nothing
regressed; they were measured with a different theory, and in some cases a
different n(z), from what the same command prints today. Those four entries now
carry a pointer to this section so the mismatch is not rediscovered as a bug.

### What the check prints now (REPT, plain covariance)

```
tracer   median   ell=0   ell=2  k-trend   |corr| ours   DESI
BGS       2.709   2.536   2.820     1.21         0.039  0.072
LRG1      4.317   3.965   4.623     1.00         0.034  0.073
LRG2      3.858   3.610   4.240     0.95         0.027  0.070
LRG3      3.262   2.980   3.407     0.88         0.017  0.062
ELG2      1.184   1.139   1.223     0.93         0.007  0.042
QSO       1.187   1.159   1.213     1.01         0.002  0.034
```

Against §45's per-tracer record of 2.275 / 3.410 / 3.139 / 2.867 / 1.497 /
1.166, every entry has moved, and **for two reasons that must not be conflated**:

  - the Kaiser → REPT change here. On LRG2 alone the median goes 3.279 → 3.858
    and the k-trend 0.73 → 0.95;
  - §85/§87's density rework. ELG2's n̄ moved 17%, and our covariance depends on
    it through (P + 1/n̄)², which is almost certainly why ELG2 goes *down*
    (1.497 → 1.184) while every other bin goes up.

Attributing the whole shift to the theory would be wrong and would leave ELG2
looking anomalous when it is not.

### The k-trends are the part worth reading, and they got better

§56 quarantined the ratio LEVELS (unverified normalization) but kept the
k-trend as usable, since a constant factor cancels in hi/lo. On REPT those
trends sit at **1.00 ± 0.10 across all six tracers** with no systematic tilt,
while the levels span 1.18–4.32. Shape agrees everywhere; level does not, and
level is exactly the part §56 could not verify.

LRG2's Kaiser-era 0.73 was the theory, not the covariance: the Gaussian
covariance goes as (P + 1/n̄)², so the k-tilt inherits the theory's, and Kaiser
and REPT differ most at high k — which is where the second bin sits.

**§45's k-shape claims survive intact.** It reported LRG2 flat in k
(2.77 / 2.97 / 2.79) and BGS rising; today LRG2 is 0.95 and BGS 1.21. Same
story. Only the levels moved, which is the §94 pattern again: shape is the
trustworthy part of this comparison, level is the contaminated one.

### `comparison_plots.py`: `sigma` folded into `forecast`

`shapefit_sigma_vs_desi.png` and `shapefit_sigma_comparison_dr1.png` drew
the same Fisher and DESI points from one `_gather` call. `forecast` also
carries the MCMC estimator — the §94 comparison — so it absorbed `sigma`'s only
unique content, the printed ratio-to-DESI, and `plot_sigma` is gone. Both
estimators now get a ratio label (Fisher blue, MCMC orange), offset
horizontally rather than stacked below: the old fixed `(0, -14)` offset had no
collision handling, so LRG1 σ(qiso) and QSO σ(m) were overprinted or clipped —
the interesting cases. Positional default is now `forecast`.

Dropped with it: `plot_sigma` could overlay several theories at once
(`--theory kaiser rept`). `--theory kaiser` still renders Kaiser alone. Given
§86, a Kaiser σ overlay is not a thing to encourage.


## §97 — DESI ships no stat-only full shape, but two products we did not have, and §95 confirmed independently

§95 closed the systematic-template candidate and noted the remaining route —
measuring DESI's full-shape systematic budget the way `--regen-syst` does for
BAO — needs a stat-only product we do not hold. Checked against the published
DR1 VAC listing rather than assumed.

### There is no stat-only full-shape likelihood

The systematic tags in
`.../dr1/vac/dr1/full-shape-bao-clustering/v1.0/data/likelihood/` are
`stat-only`, `syst`, `syst-hod` and `syst-rotation-hod-photo`, and **`stat-only`
appears only on `bao-recon`**. The BAO differencing that makes
`DESI_SYST_INFLATION` a measurement has no full-shape analogue. That blocker is
now confirmed from the archive, not inferred from what happened to be local.

Two products we did not have were fetched into
`~/data/desi/bao_dr1/likelihoods/` (12 files, 4.8 MB, sizes verified against
the listing; identical sizes across tracers are expected — these bundles have
fixed shapes).

### `likelihood_shapefit_*`: DESI's compressed likelihood, in our basis

36 KB per tracer, and it is exactly the object our forecast produces: a **4×4
covariance over (qiso, qap, df, dm)**, plus the measured values and `zeff` /
`DV_over_rd_fid` as attributes. LRG2 carries qiso 0.96749, qap 1.0367,
df 1.02327, dm 0.02232 at zeff 0.7057956, DV/rd_fid 16.4588684.

It is the **`+bao-recon` joint fit**, i.e. `sf_bao`, so it is NOT a replacement
for the `sf` numbers `desi_reference` transcribes and must not become the σ
target for a power-only forecast. Its σ against Appendix A:

```
tracer    qiso    qap    fsr      m
BGS       0.43   0.94   1.12   0.77
LRG1      0.59   0.56   0.88   0.93
LRG2      0.64   0.65   0.91   0.98
LRG3      0.60   0.58   0.90   0.88
ELG2      0.72   0.66   0.84   0.94
QSO       0.93   0.99   0.96   1.01
```

Tightest on `qiso`, moderate on `qap`, barely moving `m` — which is what adding
post-reconstruction BAO to a full-shape fit should do, and is a decent
consistency check on the Appendix A transcription even though it cannot
validate it directly. Its value is as a machine-readable source of DESI's exact
4×4, especially the correlations, which are currently hand-typed.

### `syst-hod` vs `syst-rotation-hod-photo`: the same systematics, two ways

Not what the names suggested. The `syst-rotation-hod-photo` window is
**(72, 1047)** — 3 × 349 with no trailing columns and no `rotation` / `photo`
groups at all — against **(72, 1050)** with both in `syst-hod`. So DESI ship one
variant that marginalizes rotation and photo as templates at inference time,
and one that folds them into the covariance instead. Differencing the
covariances gives their own value for precisely what §95 estimated.

The covariance increment is large:

```
tracer   diag ratio (rot-hod-photo / hod): median     max
BGS                                       1.0272   15.13
LRG1                                      1.1209   11.13
LRG2                                      2.1644  102.84
LRG3                                      2.6696  173.34
ELG2                                      1.4012   83.21
QSO                                       1.9720   40.54
```

The effect on our four marginalized σ is not:

```
tracer      qiso       qap  f_sigmar         m
BGS       1.0169    1.0058    1.0186    1.0061
LRG1      1.0000    1.0011    1.0009    1.0005
LRG2      1.0150    1.0097    1.0062    1.0011
LRG3      1.0012    1.0106    1.0082    1.0047
ELG2      1.0055    1.0184    1.0483    1.0985
QSO       1.0013    1.0075    1.0029    1.0088

median 1.0061, range 1.0000-1.0985
```

**This confirms §95 by a wholly different mechanism.** §95 built the inflation
itself from the templates and prior variances in the `syst-hod` window; this
uses DESI's own covariance with the systematics already in it and no templates.
Median 1.006 against §95's ~1.00–1.03, and both isolate ELG2's `m` as the sole
outlier (1.10 here, 1.18 there). Same answer, same exception, independent
routes.

LRG3 is the sharpest illustration: its covariance diagonal more than **doubles**
(median 2.67, √ = 1.63) and its four σ move by 0.1–1.1%. The systematic content
lives almost entirely in directions the compressed parameters are insensitive
to, absorbed by nuisance marginalization the forecast was already doing.

### What this does and does not settle

Settled: rotation and photometric systematics cost ~1%, now measured twice by
independent routes. The candidate is closed.

NOT settled: HOD systematics are in **both** files and cannot be differenced —
there is no no-systematic full-shape variant — so the total budget remains
unmeasured. This is not "systematics are ruled out."

But it weakens that hypothesis. Two of the three named components are bounded at
~1% combined, and the mechanism now watched twice — large covariance inflation,
negligible marginal impact — is exactly what would have to fail for HOD alone to
deliver the 15–25% the residual needs.

Running total on the §94 residual: covariance, model and nuisance basis, fit
configuration, n̄, the systematic templates and now DESI's own rotation+photo
treatment are all excluded, two of them by duplicate measurement. ~24% remains
unexplained, with the systematic explanation looking less likely than when §95
named it.


## §98 — the data covariance, finally looked at as a matrix

§94 concluded that the covariance carries the per-tracer σ structure, but every
statement about it rested on summary scalars: the `--check cov` table's median
diagonal ratio, its k-trend, and two mean |off-diagonal| numbers. The full
72×72 object had never been drawn. `bao/comparison_plots.py` has had that plot
since the BAO work (`bao_cov_comparison_{cov,corr}_dr1.png`); shapefit's
nearest things were `_plot_cov`, which draws only the DIAGONAL as σ vs k plus a
diagonal ratio, and `comparison_plots.py covmat`, which is the 4×4 **target**
covariance over (qiso, qap, f_sigmar, m) and not the data covariance at all —
a confusion this session hit twice.

`--check cov --matrix` now writes `shapefit_datacov_corr_vs_desi.png` (§100
renamed it from `shapefit_cov_comparison_corr_dr1.png`):
three rows (ours, DESI, difference) × six tracers, on the same layout as bao so
the two analyses read side by side, with a rule at nk marking the ℓ=0 | ℓ=2
block boundary.

### What it shows

Ours is very close to diagonal, carrying only a faint smooth positive
background in the ℓ=0 block — the SSC term. DESI's carries a strong
near-diagonal band **plus** broad positive correlation across both blocks, and
is visibly noisy, as an EZmock covariance should be. The difference is a blue
band hugging the diagonal in every tracer, strongest in BGS/LRG1/LRG2/LRG3 and
weakest in ELG2/QSO.

That is the picture behind the scalars: our mean |off-diagonal| runs 0.002–0.039
against DESI's 0.034–0.073. Nothing new is measured here; what changes is that
the *shape* of the disagreement is now visible, and it is concentrated near the
diagonal rather than spread over the matrix.

**This is the one element-wise covariance comparison in this project that §56
does not quarantine.** §56's objection is that the files carry no normalization
metadata and the level was only ever verified for the data vector. A
correlation matrix divides the diagonal out, so an unknown normalization
cancels by construction.

### The panel that was dropped, and why it will not come back

A raw-covariance panel matching `bao_cov_comparison_cov_dr1.png` was written,
drawn, and removed. It was blank. Var(P) goes as (P + 1/n̄)² / N_modes with
N_modes ∝ k², so the diagonal falls several **decades** across [0.02, 0.2], and
one linear max|C| scale per tracer renders everything except the lowest-k
quadrupole bins white. bao gets away with the identical layout because ξ's
covariance is far flatter in separation — the layout does not port from config
space to Fourier space.

A symlog norm would make it legible, and it still would not earn its place: the
k-dependence of the level is already in `--plot` (log-y σ vs k) and in the
`--check cov` table, and the level itself is what §56 quarantined. So shapefit
deliberately has **no** counterpart to `bao_cov_comparison_cov_dr1.png`.
Recorded so the absence reads as a decision rather than an omission.

### The missing coupling is real; `W C Wᵀ` is still not the fix

The blue band is a genuine approximation in our covariance, and it should not
be explained away by §44. `fkp_analytic_cov` states its own limits in its
docstring: *"Periodic-box / Padmanabhan limit: diagonal in k ... **No window
mode-coupling**"*, and *"each value an (Nk, Nk) matrix that is **diagonal**
(off-diagonal = 0 in this approximation)"*. We apply no window matrix anywhere.
The broad background visible in row 1 is the SSC term; `fkp_analytic_cov` alone
is a pure diagonal.

§44's phrase "already the covariance of the window-convolved estimator" is a
statement about **normalization, not coupling**, and reading it more broadly is
a mistake this entry made in its first draft. The survey geometry enters
through the FKP integrals over n(z) slices — `I_22 = Σ V_i n_i² w_i²`, with the
whole expression carrying `1 / I_22²` — and that `I_22` is the same
normalization DESI divide their measured P-hat by. So the AMPLITUDE is already
that of the observed estimator, for this survey's effective volume. Nothing in
it produces correlations between k bins.

§44's conclusion survives on those narrower grounds: `W C Wᵀ` attacks a
*coupling* deficit by re-applying a *normalization* the matrix already carries,
which is precisely why §44 measured it suppressing the variance by ~5/M_eff.
"We already have the geometry in the amplitude" is the argument; "we already
have coupling" is not, and would be false.

### What is still open

Whether the missing coupling matters for σ is a separate question this plot
does not answer, and there is partial evidence that it does: §94 put DESI's
full covariance — coupling included — into our Fisher, and σ moved by 12–60% on
BGS/LRG1/LRG2/LRG3 and 7–17% the *other* way on ELG2/QSO. Both halves matter.
A one-sided "moved by 12–60%" reading, which an earlier version of this
paragraph gave, hides that the swap is not even a uniform rescaling — which is
if anything the stronger argument that the difference is not cosmetic.

That test still cannot ATTRIBUTE the shift: substituting DESI's covariance
changes the coupling and the level together, and §94's own point was that the
level is the part §56 cannot verify. So it bounds the size of what is at stake
without saying how much of it is the coupling.

So the plot sharpens §94 rather than settling it. What it establishes is that
the disagreement is concentrated near the diagonal and varies per tracer; what
it does not establish is how much of the σ gap that accounts for. Adding
mode-coupling properly would mean a covariance model that has it from the
start, not a matrix multiplication applied to this one.


## §99 — the §94 swap, as a plottable series

§94 is the central result of this stretch and existed only as a table:
`check_sigma` prints and does not draw, and `comparison_plots.py` never called
`cov_override`. So the one comparison that separates the covariance from
everything else had no figure.

`comparison_plots.py forecast --desi-cov` adds a fourth series — our Fisher
with DESI's covariance substituted, theory and Schur marginalization held fixed
— to the three already there (DESI published, Fisher, MCMC). The whole
decomposition is then readable off one figure: blue → green is what the
covariance accounts for, green → black × is what survives it, and blue → orange
is what the estimator contributes.

Written to `shapefit_sigma_comparison_dr1_desicov.png`, a **separate file**,
following the precedent `plot_mean` set for its two `--reference` modes: a
variant does not silently overwrite the canonical plot.

With the series on, the two labelled ratios become Fisher and Fisher-with-
DESI-cov, since that pair *is* the §94 decomposition; MCMC keeps its marker and
loses its number. Three numbers under four coincident markers is exactly what
§96's horizontal offset was introduced to avoid.

Verified against §94's table — per-tracer means of the green labels are
0.638 / 0.753 / 0.645 / 0.568 / 0.735 / 0.815 against §94's recorded
0.636 / 0.751 / 0.648 / 0.567 / 0.738 / 0.816.

The figure makes one thing plainer than the table did: green sits BELOW blue on
BGS/LRG1/LRG2/LRG3 and ABOVE it on ELG2/QSO — the sign flip §94 found — and the
green points cluster visibly tighter than the blue ones, which is the 44%
scatter reduction in visual form.


## §100 — plot names now say TARGET or DATA, because four of them did not

Four shapefit figures were named out of "cov", "corr" and "matrix" for two
completely different objects, and the ambiguity cost real time twice in one
session — `comparison_plots.py covmat` was reached for as the data covariance
when it is the 4×4 target one, and `shapefit_cov_comparison_corr_dr1.png` reads
as a covariance when it plots a correlation.

```
shapefit_covar_matrix_vs_desi.png       -> shapefit_targetcov_matrix_vs_desi.png
shapefit_corr_matrix_vs_desi.png        -> shapefit_targetcov_corr_vs_desi.png
shapefit_cov_vs_desi_{label}.png        -> shapefit_datacov_diag_vs_desi_{label}.png
shapefit_cov_comparison_corr_dr1.png    -> shapefit_datacov_corr_vs_desi.png
```

The distinction that matters is **target (4×4, over qiso/qap/f_sigmar/m) vs
data (72×72, over ℓ and k)**, not cov vs corr, so the prefix now carries it and
the suffix says how it is rendered. §98's reference was updated; older sections
(§18, §66, §78) keep the names they were written with, and this entry is the
map — the files are gitignored and regenerable, so nothing is lost by the old
names simply not existing any more.

This drops filename parity with `bao_cov_comparison_{cov,corr}_dr1.png`, which
was a weak reason to keep them: the parity worth having is the LAYOUT, so the
two analyses' figures read the same, and renaming does not touch that. The
`_dr1` suffix went too — every shapefit figure is DR1 and only the mean plot
ever needed a release tag.

### The subcommands too

`covmat` and `corrmat` carried the same ambiguity one level up — they name the
4×4 TARGET covariance as though it were the data covariance, which is exactly
the mistake that got made twice. They are now `targetcov` and `targetcorr`, and
the old spellings are **gone**, not aliased: nothing outside
`comparison_plots.py` ever referenced them, and these are plotting scripts whose
output is regenerable, so there is nothing to stay compatible with. §18 and §66
say `covmat`; this entry is the map.


## §101 — a smoke test could destroy a deliverable, three times

Every plotting entry point wrote to a FIXED filename regardless of how many
tracers it was handed. `--tracers LRG2` is the cheapest way to exercise a code
path, so the natural way to check a plotting change silently overwrote the
canonical six-tracer figure with a one-tracer version. It happened three times
in one session — twice while verifying §96's consolidation and the §100 rename,
once while testing the subcommand aliases — and each time it was caught only by
noticing the file size.

`util.subset_tag(tracers, all_tracers)` returns `""` for a full run and a tag
otherwise (`_subset-LRG2`, `_subset-LRG2-QSO`, `_subset-4tracers`), applied at
every call site in `comparison_plots.py` and `compare_to_desi.py`. A subset run
now writes its own file and cannot touch the canonical one.

The alternative was to refuse the write. A tag is better: the smoke test still
produces something to look at, which is the point of running it, and the
guarantee — *a partial run cannot overwrite a full one* — is the same.

Verified by md5: after subset runs of `targetcov`, `rho` and `--check cov
--matrix`, all three canonical figures are byte-identical, and three
`*_subset-*.png` files appeared alongside them.

This is a process defect rather than a physics one, but it is the kind that
wastes an afternoon when a figure in a talk turns out to be one tracer wide.


## §102 — three things the covariance comparison actually says

§94–§99 left three measurements unrecorded, all of which sharpen where the
covariance disagreement lives.

### 1. The rotated variant, and why neither is clean

`check_sigma` calls `_cov_path(tracer, rotated=False, thetacut=False)`, so every
swap number in §94, §96, §98 and §99 used the **plain** covariance. DESI's
published `sf` constraints come from the rotated-window, theta-cut-0.05
analysis. Run both:

```
                              median  mean|1-r|      range   per-tracer sd
our covariance                 0.822      0.202  0.53-1.19          0.162
DESI cov, plain (what §94 used) 0.690      0.307  0.50-0.96          0.091
DESI cov, rotated+thetacut      0.751      0.252  0.54-1.00          0.084
```

The rotated covariance recovers about a third of the aggregate damage and
*improves* the structural result — per-tracer scatter reduction goes from 44%
to **48%**. But it does not change the sign: DESI's covariance, either variant,
still makes aggregate agreement worse than ours does.

**Neither pairing is self-consistent**, which is the honest statement. The plain
covariance matches our unrotated derivatives but not DESI's fit; the rotated one
matches DESI's fit but is substituted into a Fisher whose derivatives are not
rotated, and rotation is a linear transform of the data vector. The residual is
**bracketed at 0.69–0.75**, not pinned by either. Quoting one number from one
variant, as §94 did, overstates the precision.

### 2. The off-diagonal structures differ in KIND, not amount

§98 says we "lack coupling". That understates it. LRG2 monopole, mean
correlation at separation |i−j|:

```
|i-j|      ours     DESI   ours-DESI
    0    1.0000   1.0000      0.0000   <- 1 by construction, no information
    1    0.0699   0.5098     -0.4400   <- the blue band in the §98 plot
    2    0.0696   0.1771     -0.1075
    3    0.0694   0.1123     -0.0430
    4    0.0690   0.1030     -0.0339
    5    0.0687   0.0955     -0.0269
```

Ours is **flat** — 0.0699, 0.0696, 0.0694, 0.0690, 0.0687, barely decaying. That
is the SSC term; `fkp_analytic_cov` alone is exactly zero off-diagonal. DESI's
**decays**, 0.51 → 0.18 → 0.11 → 0.10, which is the signature of window
convolution making neighbouring bins share modes.

So it is not that we have less of the same structure. We have a broad flat
correlation from super-sample covariance, and DESI additionally have a sharply
peaked one from the window that we do not model at all. Two different objects,
not one object at two amplitudes.

### 3. The variance excess is confined to the cosmic-variance regime

The diagonal ratio ours/DESI is not a smooth spread but a split:

```
BGS 2.709 | LRG1 4.317 | LRG2 3.858 | LRG3 3.262 || ELG2 1.184 | QSO 1.187
```

Four bins at 2.7–4.3×, two at ~1.19×. §45 found this and attributed it: the
excess is confined to the **cosmic-variance-dominated** tracers, and in the
shot-noise-dominated limit it nearly vanishes. Variance goes as (P + 1/n̄)²; for
ELG2/QSO the 1/n̄ term dominates and we take n̄ straight from DESI's own n(z)
tables, so agreement there is close to a null test. For BGS/LRG the P² term
dominates, and P and V_eff are things we MODEL. The disagreement is localised to
the modelled part. §45 saw it from the other side too: DESI's bundle covariance
implies V_eff/V_geom of 0.99 / 1.06 for ELG2/QSO against 1.29–1.82 for BGS/LRG.

**Update to §45's version.** Its numbers are Kaiser-era and pre-§85/§87 (§96).
On REPT, ELG2 sits at 1.184 and QSO at 1.187 — indistinguishable, despite n̄P
differing by ~3× (0.63 vs 0.21). §45's "scales with n̄P" ordering is gone; it now
reads as a binary dense/sparse split. Two points cannot settle a trend, so this
is recorded as the ordering not reproducing, not as a new law.

**And it argues against §56's normalization worry being the whole story.** A
wrong normalization in DESI's files is a single factor applied uniformly. It
cannot produce a regime-dependent split where sparse tracers agree to 18% and
dense ones disagree by 3–4×. So the level difference is at least partly
physical.

### What this changes

The covariance problem is now the most localised it has been: not "our
covariance is wrong", but **our cosmic-variance term is ~3–4× too large where
cosmic variance dominates, our shot-noise term is right, and we have no window
mode-coupling at all**. That also explains §94's sign flip mechanically — ELG2
and QSO are the two bins where swapping DESI's covariance *loosened* us, and
they are exactly the two whose diagonal was not inflated to begin with.

It does not close the σ residual. With DESI's covariance in either variant our
Fisher is still 25–31% tighter than their posterior, which remains on the
derivative/estimator side, where §19 reports no model differences and §93 bounds
the Fisher-vs-posterior share at 5–15%. Those two statements still do not add up.


## §103 — the covariance error was MASKING a uniform problem, not creating structure

§94 said the covariance carries the per-tracer σ structure. True, and it
understates what is happening. Put the data-covariance excess next to the target
σ ratio:

```
tracer   datacov ours/DESI   target P/D (our C)   target P/D (DESI C, rot)
BGS               2.709              0.765                    0.705
LRG1              4.317              1.103                    0.815
LRG2              3.858              0.931                    0.712
LRG3              3.262              0.764                    0.617
ELG2              1.184              0.639                    0.807
QSO               1.187              0.791                    0.832
```

**The tracers with the worst covariance have the best-looking σ.** LRG1's
covariance is 4.3× too large and its σ agrees to 10%; ELG2's covariance is right
to 18% and its σ is off by 36%. Spearman between the covariance excess and the
target agreement is **+0.77** with our covariance and **−0.14 (p = 0.79)** once
DESI's is substituted — the correlation exists only while our covariance error
is present.

So the dense bins are two errors cancelling. Our Fisher is systematically too
tight, and an inflated cosmic-variance term pushes σ back up toward DESI's
published values; where the inflation is largest the cancellation is most
complete and the agreement looks best. Remove it and LRG1 falls 1.103 → 0.815,
LRG2 0.931 → 0.712.

**ELG2 and QSO are not the anomaly, they are the clean measurement.** Their
covariance is nearly right, so nothing masks the underlying over-tightness. They
looked like the worst two bins in §86 and every scorecard since; they are the
only ones not being flattered.

On a common covariance the structure collapses: spread ×1.73 → ×1.35, sd
0.162 → 0.084, all six at 0.62–0.83.

### Consequence for how the residual is described

There is no real per-tracer structure in the physics. There is **one roughly
uniform 20–35% over-tightness, plus a covariance artifact laid over it that is
largest where cosmic variance dominates**. §86's "the spread is per-TARGET, not
per-tracer" and §94's "the covariance carries the structure" were both reading
the artifact.

This also disposes of the thing that looked paradoxical for most of §94–§102 —
why substituting DESI's own covariance made aggregate agreement *worse*. It
removes the compensation and exposes the real gap. Nothing was wrong with the
swap; the pre-swap numbers were flattering us.

### And it raises the stakes on the covariance bug

A uniform σ offset can be documented and shipped: the emulator's accuracy target
is the Fisher pipeline, not DESI's published values. **The cosmic-variance
discrepancy cannot.** It is 3–4× on four of six bins, and the CV term goes as
P², so it moves with cosmology — exactly the axis the emulator is trained over.
Whatever its cause, it is a label-shaped problem rather than a calibration
offset, and it is the one finding in §94–§103 that has to be resolved rather
than recorded.

### Which side is wrong is NOT established

An earlier version of this section said "our cosmic-variance term is too large".
That asserts a direction the evidence does not fix. What is eliminated:

  - **P is not the cause.** `--check pk` on REPT gives P0 ratios of 0.885 /
    1.049 / 0.950 / 1.165 / 0.990 / 0.791 — within ±20%, with no dense/sparse
    pattern (QSO is the lowest and it is sparse; LRG3 the highest and dense).
    A 3–4× CV excess needs P high by √3.3 ≈ 1.8×.
  - **Shot noise is not the cause** (§46, confirmed to 42 ppm).
  - **A global volume or mode-count error is not the cause**: it would scale the
    CV and shot terms together and could not leave sparse tracers agreeing to
    18% while dense ones differ by 3–4×.

That leaves two candidates with opposite signs. Either the FKP integral
combination is wrong in the CV-weighted term specifically (I_44 carries n⁴w⁴,
I_24 carries n²w⁴, so an n(z)-slicing or weight error hits them unequally), or
**DESI's EZmock covariance under-represents cosmic variance for dense tracers** —
which is §45's original claim, withdrawn by §56. §102's regime-dependence
argument partially rehabilitates it: a normalization artifact cannot be
regime-dependent, and §45's V_implied/V_geom of 1.29–1.82 for the dense bins is
unphysical on DESI's side, not ours.

**And we cannot appeal to our own validation, because there isn't one.**
`fkp_analytic_cov`'s docstring says "Calibrated against thecov at fid (see
validate_thecov_lrg2.py)". That script does not exist, no `thecov` comparison
appears in either changelog, and `NORM_CALIB` is still 1.0 — its untuned
default, commented "pure literature formula; will be tuned to <5% match". The
analytic covariance has never been checked against an independent
implementation.

So the next step is not more comparison against DESI. It is validating
`fkp_analytic_cov` against an independent Gaussian covariance code on one dense
tracer. That attributes the 3–4× to a side, which nothing done in §94–§103 can.


## §104 — our Gaussian covariance is correct to 0.02%, so the discrepancy is not in the formula

§103 left two candidates with opposite signs for the 2.7–4.3× covariance excess
on the dense bins, and no way to choose: our CV-weighted integrals, or DESI's
EZmocks under-representing cosmic variance. Comparisons against DESI cannot
attribute it — two independent implementations of the same formula can.

`thecov` was installed the whole time. `bao/validate_thecov_lrg2.py` — the file
`fkp_analytic_cov`'s docstring has always cited and which did not exist — now
runs the comparison in the periodic-box limit our formula explicitly reduces to,
so no window, randoms or cutsky machinery can masquerade as a bug in either
code. Ours gets a single uniform slice, which also removes the FKP weight as a
confound: with one slice the w⁴ in I_44/I_34/I_24 and the w² in I_22 cancel
identically.

```
nP(k=0.1)   regime              ell=0 ours/thecov    ell=2
     0.038  shot-noise                     1.0002   1.0002
     0.190  shot-noise                     1.0002   1.0002
     1.479  cosmic-variance                1.0002   1.0002
     7.587  cosmic-variance                1.0002   1.0002
```

**0.02% on the diagonal, worst case 0.41%, across a 200× range in n̄P and both
multipoles.** Both codes also sit ~1% above the textbook
2(2π)³(P + 1/n̄)²/(V·V_k) — the same 1%, for the same reason: finite-bin
effective mode counting, which the closed form ignores and both codes handle.

`NORM_CALIB` stays at 1.0. The docstring's "will be tuned to <5% match" was
never needed; the pure literature formula was already right. Its claim to have
been "calibrated against thecov" is now true rather than aspirational.

### What this attributes, and what it does not

**Ruled out: the core Gaussian formula and its normalization.** Combined with
§103 (P is within ±20%, and 3–4× needs 1.8×) and §46 (shot noise to 42 ppm),
every ingredient of the box-limit covariance is now independently verified. The
3–4× is not in any of them.

**Not tested, and now the only thing left on our side: the n(z) slicing and the
multi-slice FKP weighting.** The box test uses one uniform slice by design.
Where the real pipeline differs is `load_nz_slices` and the w_i = 1/(1+n_i
P_FKP) weighting across slices, which enter I_44 as n⁴w⁴ against I_24's n²w⁴ —
unequal powers, so a slicing or weight error hits the CV term harder. That is
exactly the regime dependence §102 measured, and it is the remaining candidate.
Testing it needs `thecov.geometry.SurveyGeometry` and randoms, which is a much
heavier build than this was.

**The other side is still live.** §45's claim that DESI's covariance sits below
the cosmic-variance floor was withdrawn by §56 on two grounds: an unverified
normalization, and a periodic-box mode count applied to a cutsky estimator.
§102 weakened the first (a uniform normalization error cannot be
regime-dependent) and this entry weakens the second (the box mode count is now
verified against an independent implementation). Neither is a proof, and §45
should not be reinstated on this — but it is no longer the weaker of the two
candidates, which is how §56 left it.


## §105 — every ingredient on our side is now verified, and the discrepancy survives

§104 ruled out the core Gaussian formula. Two things finish the elimination.

### thecov's box mode cannot test the slicing, so the heavy build was dropped

`BoxGeometry.set_nz` collapses an n(z) to a single volume-weighted scalar —

```python
bin_volume = fsky * np.diff(comoving_radial_distance(zedges)**3)
self.nbar   = np.average(self.nz, weights=bin_volume)
```

— with no I_22/I_44 integrals and no per-slice w_i. So it reduces to exactly the
single-n̄ case §104 already validated. thecov's multi-slice FKP treatment lives
only in `SurveyGeometry`, which is inherently windowed, so that comparison could
not have separated a slicing error from a window difference. The `SurveyGeometry`
build was abandoned before it started, on those grounds rather than on cost.

(The DR1 randoms are local — §88, 22 GB in `~/data/desi/lss_dr1`, NGC+SGC × nran=2
for all five parents — so the obstacle was never the data.)

### V_eff, the last untested quantity, is right

§46 verified the shot noise to 42 ppm, and shot noise is the I_24/I_22²
combination, so I_22 is right. The CV term is I_44/I_22², leaving
**I_44 = Σ V_i n_i⁴ w_i⁴** as the only untested piece — and that is essentially
V_eff = ∫[n̄P/(1+n̄P)]²dV, which DESI publish in Table 1.

```
tracer   our V_eff   DESI V_eff   ours/DESI   datacov excess
BGS          0.448         0.52       0.862            2.709
LRG1         0.847         0.79       1.072            4.317
LRG2         1.311         1.22       1.075            3.858
LRG3         1.721         1.53       1.125            3.262
ELG2         1.265         0.83       1.524            1.184
QSO          0.620         0.46       1.347            1.187
```

Agreement is **7–13% on the four bins whose covariance is 3–4× off**, and the
residual anti-correlates with the excess again: LRG1 has the largest excess and
the best V_eff agreement. The sign is wrong as well — ours is slightly LARGER
than DESI's for the LRG bins, which makes our variance slightly smaller, not
3–4× bigger. I_44 cannot be the cause.

### The elimination is now complete on our side

  - the Gaussian formula and its normalization — §104, 0.02% against thecov
  - P(k) — §103, within ±20%, where 3–4× needs 1.8×
  - the shot noise and I_22 — §46, 42 ppm
  - I_44 / V_eff — this entry, 7–13% on the affected bins

Every ingredient of our covariance diagonal has been checked against something
external, and the 2.7–4.3× survives all of it. Propagating the residual
uncertainties (P enters squared) bounds what they can jointly explain at well
under 2×.

### So the weight of evidence has moved to DESI's side, with caveats

§45 claimed DESI's covariance sits below the cosmic-variance floor. §56 withdrew
it on two grounds, and both have since weakened: the unverified normalization
(§102 — a uniform normalization error cannot be regime-dependent) and the
periodic-box mode count (§104 — now verified against an independent code).
Note also that §56's window argument runs the WRONG WAY here: a window
redistributing modes reduces the count of independent ones, which raises
variance. It cannot explain DESI's being lower.

**This is not a reinstatement of §45.** What is established is negative — the
discrepancy is not in any ingredient of ours that can be checked — and "not ours"
is not the same as "theirs". EZmocks are approximate by construction and their
large-scale amplitude is the natural suspect, but nothing here measures that.
The honest statement is that the burden has shifted, not that it has been
discharged.

### Consequence for the emulator

§103 flagged the CV discrepancy as label-shaped rather than a calibration offset,
because it moves with cosmology. That still holds, but the reading changes: if
our covariance is right, the labels are right, and what is wrong is the DESI
comparison rather than the training data. That would make the σ residual a
documentation problem after all — which is the first time this stretch has
pointed that way.


## §106 — the window is the missing factor: §105 is inverted

§105 concluded, by eliminating every checkable ingredient of our covariance,
that the weight of evidence had moved to DESI's mocks. It named the one thing
the box limit could not see: the survey window. `thecov`'s `SurveyGeometry`
computes the windowed Gaussian covariance from the randoms directly, so it can
arbitrate — and it does. **The conclusion reverses.**

`bao/validate_thecov_survey_lrg2.py` builds `SurveyGeometry` from the DR1 LRG
randoms (10,358,103 in 0.6 < z < 0.8, NGC+SGC × nran=2, α = 0.0772) and hands
BOTH analytic codes the identical P0/P2/P4, so `ours/thecov` isolates the window
treatment with P cancelling, and `thecov/EZmock` tests DESI's mock against an
independent windowed calculation with our code out of the loop.

```
             ell=0   ell=2      (kmodes=1500 run)
ours/thecov  3.773   4.329       3.771 / 4.374
thecov/EZ    0.721   0.770       0.719 / 0.775
ours/EZmock  2.834   3.465
```

> **SUPERSEDED (§109).** The `thecov/EZ` row was measured with a **Kaiser** P,
> which §107 later found and fixed in this same file. That row does not cancel
> the P — EZmock is fixed and does not move when ours does — so unlike
> `ours/thecov` it was NOT immune. Re-run on REPT: **0.865 / 0.974**, confirmed
> independently by `shapefit/cov_three_way.py`. Everything below that reasons
> from 0.721 understates how well thecov matches DESI.

**Our unwindowed covariance is ~3.8–4.3× too large.** An independent windowed
Gaussian covariance, from our own randoms, in a different formalism (Wadekar &
Scoccimarro 2019, which thecov implements), lands near DESI's EZmock.

### The first run's numerical warning was real, and did not matter

At `kmodes_sampled=1500` thecov returned a matrix with two negative eigenvalues,
complex, and asymmetric. That is what under-sampled window kernels look like and
the ratios were not trustworthy on it. At 5000 the health line reads
`max|Im(eig)|=0.000e+00  min Re(eig)=5.916e+02` — real, positive definite — and
the ratios moved by **less than 1%**. The first numbers were right; there was no
way to know that without the 2h16m rerun, and the script now prints the check
rather than leaving it to a stderr warning nobody reads.

Remaining: the matrix is still 7.5% asymmetric (thecov's estimator is not exactly
symmetric; symmetrizing is standard and was not done), and the lowest-k bin sits
at 7.25 rather than ~3.8, where window effects are largest.

### The k-trend is non-Gaussian covariance, not noise

> **WRONG TWICE, see §109.** (1) The steepness was mostly the Kaiser P: Kaiser
> has no EFT corrections, so it underestimates P increasingly with k, dragging
> thecov's covariance down increasingly with k and manufacturing the trend. On
> REPT it is 0.949 → 0.823, a factor 1.15 rather than 1.76. (2) What remains is
> **SSC, not the trispectrum** — it is monopole-specific (ℓ=2 sits at 0.974) and
> our own `C_SSC` has both the right multipole ratio (27:1) and the right
> k-shape. Adding it flattens ℓ=0 to 0.964 across the whole range. The real
> trispectrum residual is ~4%, not the ~45% claimed here.

`thecov/EZmock` runs 0.955 at k = 0.048 down to 0.544 at k = 0.198, in BOTH runs,
so it is structure. That is the signature of the trispectrum: thecov is
Gaussian-only, EZmock is a mock and carries the non-Gaussian terms, and NG
contributions grow with k. Gaussian matches the mock where Gaussian dominates and
falls short where it does not.

The whole picture is coherent for the first time since §94: ours ≫ both because
we have no window; thecov ≈ EZmock at low k; thecov < EZmock at high k by the NG
amount. Nothing is left unexplained.

> "Nothing is left unexplained" was the tell. It was reached by finding one
> mechanism that had the right sign for one curve, on a measurement carrying an
> uncorrected theory bug, without checking the other multipole — which was
> already sitting at 0.974 and would have falsified the trispectrum reading
> immediately.

### Consequences

**§105 is wrong and this entry supersedes it.** Its elimination chain was sound
— formula (§104, 0.02%), P (§103), shot noise (§46), I_44/V_eff (§105) — and its
conclusion did not follow, because "every ingredient I can check is fine" is only
as strong as the list of ingredients. The window was not on it.

**§45 stays withdrawn, and §56 was right for the right reason.** §56's second
objection was that a periodic-box mode count does not govern a weighted, windowed
cutsky estimator. §104 verified the box formula and §105 read that as weakening
the objection. It did not: the formula being right in the box is exactly
compatible with the box being the wrong limit, which is what §56 said.

**Fixing this makes the σ agreement worse, which was predicted.** §103 found the
inflated covariance was masking a too-tight Fisher, and quantified the
compensation; this identifies the inflation as the window and puts it at ~4×.
Correcting it moves LRG2 from P/D 0.93 to ~0.71, as §94's swap already measured.
Two errors of comparable size pointing opposite ways, one of which is now
localized and fixable.

**And it is a label problem, not a documentation one.** §103 argued that a
uniform σ offset could be shipped because the emulator's target is the Fisher
pipeline rather than DESI's published values. That no longer applies: the
covariance is wrong by a factor that depends on the survey geometry, and — via
the FKP weights w = 1/(1 + n̄P₀) — on N_tracers, which is the emulator's design
axis. The training labels are affected.

### What the fix costs

`SurveyGeometry` kernels depend only on the geometry, so they are computed once
and reused across cosmology, consistent with the pipeline's existing frame-fixing
of the window and FKP volume at `_FID`. They are NOT free in N_tracers: the FKP
weights move with n̄, and for LRG2 n̄P₀ ≈ 3.9 sits where w responds strongly, with
the training box spanning N factors 0.5–1.5 (n̄P₀ ≈ 2–6). Either frame-fix the
weights at fiducial and accept an approximation that grows away from it, or
precompute on an N grid and interpolate. Which is acceptable is measurable: run
thecov at N = 0.5/1.0/1.5 and see how much moves beyond the trivial shot-noise
scaling.

Cost per tracer is ~2h of window kernels at `kmodes_sampled=5000`, checkpointed
via `--resume-file` (the LRG2 kernels are cached at
`~/scratch/thecov_cache/lrg2_kernels_k5000.npz`, 90 MB). Six tracers is a day of
wall clock, once.


## §107 — the window factor is nearly N-independent, and the grid moves to NERSC

§106 measured the window factor for LRG2 at fiducial density. Two questions
followed: does it hold across the N_tracers design box the emulator trains over,
and what does any of it cost in the final σ rather than in the covariance
diagonal. Both are now measured.

### The N sweep: LRG2, six points, ~9% total variation

`validate_thecov_survey_lrg2.py --n-factor` scales n(z) as N_tracers does and
**recomputes** w_FKP = 1/(1 + n P0) from the scaled density rather than reusing
the catalogue column. That matters: holding the weights fixed makes the window
kernels N-independent by construction, and the test would have assumed its own
answer.

```
N       ours/thecov (ell=0)   vs fiducial
0.35          3.503              -6.9%
0.50          3.595              -4.5%
0.75          3.694              -1.8%
1.00          3.763                --
1.25          3.839              +2.0%
1.50          3.854              +2.4%
```

Smooth, monotonic, flattening at high N. **Our covariance carries no window
kernels at all** — its N-dependence is purely the FKP integrals — so any
N-dependence in thecov's kernels has to appear as N-dependence in this ratio. It
barely does: ~9% across a 4.3× range in N. One kernel set per tracer, computed
at fiducial, therefore serves the whole design box.

The `thecov/EZmock` column is NOT interpretable away from N=1: EZmock is a fixed
mock at DR1 density and does not scale when we scale N. Only the N=1.00 value,
0.721, is a real comparison.

### What it costs in σ: 2.96%, measured rather than propagated

`nsweep_sigma_impact.py` re-derives covariances from the cached kernels — the 2h
per point is the kernels, not the assembly — and pushes them through the SAME
Fisher, so every σ difference comes from C alone. Three variants: the truth at
each N, and `ff` = fiducial geometry with only the shot noise substituted, i.e.
what caching kernels at fiducial actually gives.

```
                 qiso      qap  f_sigmar        m
true(1.00)    0.01051  0.03396   0.03455  0.04614
true(0.35)    0.01425  0.04370   0.04264  0.05169
ff(0.35)      0.01385  0.04241   0.04137  0.05052

ff/true@0.35   0.9721   0.9706    0.9704   0.9773
```

**Frame-fixing costs 2.96% at the design-box edge**, biasing low, and nearly
identically across all four targets — so a single scalar function of N corrects
it, not a per-target one. §107's own propagations had bracketed this at 1.9%
(from §94's empirical σ ~ C^0.26) and 3.5% (from σ ~ √C); the measurement lands
nearer the naive √C end. Against the emulator's ~0.1% precision, 2.96% is a
systematic worth correcting, and the six points are the grid to correct it from.

Corroboration in passing: the shot-noise ratio comes out 2.782 against the naive
1/0.35 = 2.857. The 2.6% gap is the FKP weighting responding to density
(<w_fkp> 0.222 → 0.446), which is the same effect that makes the kernels
N-dependent at all.

### The number that actually matters is ~100× larger

Two comparisons in that script are easy to conflate:

```
ours vs true   no window at all vs windowed       1.42-1.47 in σ at N=1.00
ff   vs true   fiducial kernels vs per-N kernels  2.96%
```

The first is §106's bug. The second is only the cost of *caching*, and only
matters once the window is adopted. **Windowing shrinks our σ by ~30%.**

Against DESI's published values for LRG2:

```
                          qiso     qap    f_sr       m    mean
  ours (no window) /DESI  0.887   0.944   0.936   0.969   0.934
 windowed (thecov) /DESI  0.626   0.642   0.651   0.669   0.647
```

**Fixing the window takes LRG2 from 0.93 of DESI to 0.65** — agreement gets
substantially worse, exactly as §103 predicted and §106 confirmed. Of what
remains, the ~28% covariance deficit that §106 attributed to the non-Gaussian
term is already an accepted design limitation
(`feedback_no_analytic_nongaussian`); the rest is §103's uniform over-tightness,
still unexplained.

### A theory mismatch in the measurement, found and fixed

`_fiducial_multipoles` was copied from `compare_to_desi._analytic_cov_on_obs_grid`,
which uses Kaiser as a cheap control. So a **Kaiser** P was going into the
covariance (Var ~ (P + 1/n̄)²) while the Fisher consuming that covariance ran
**REPT** derivatives. Ratios between covariance variants were unaffected — they
share the P, so it cancels — but the absolute σ came out ~9% low against
production (σ(qiso) 0.01363 vs 0.01494), which quietly depressed every ratio
quoted against DESI. On REPT it reproduces production to 0.4%, and the
DESI-comparison numbers above are the corrected ones. The first draft of this
entry quoted 0.61 where the answer is 0.647.

### The grid moves to NERSC

The per-tracer window factor is entirely unmeasured and is now the open
question — LRG2 gives ~3.8, and the six tracers differ far more in footprint and
density than the N axis varies. The full grid is 6 N × 6 tracers; at ~2h per
point that is ~60h on the 64-core box and ~2h as a SLURM array across Perlmutter
CPU nodes, one separately scheduled single-node job per (tracer, N).

`scripts/` now holds the offload. The split is **kernels remote, everything else
local**, drawn where it is because `SurveyGeometry` needs randoms, thecov,
mockfactory/pypower and cosmoprimo but **not desilike** — only the cheap
downstream half touches it, and NERSC's desilike lags this box
(`reference_bedcosmo_env`). Kernels are geometry, so they are portable, and
computing them remotely buys the parallelism without importing the version skew.

  - `bao/thecov_kernels.py` — remote entry point, imports nothing from this repo
  - `scripts/make_nersc_joblist.py` — local; resolves parent catalogue, z range
    and FKP pivot into literals. The pivot especially must not be re-derived
    remotely: §49/§53 make it a per-tracer measured quantity and §77 killed the
    last uniform 1e4, so a hardcoded Eq-8.4 value would silently reintroduce a
    fixed bug.
  - `scripts/nersc_thecov_kernels.sh` — SLURM array
  - `scripts/submit_nersc_kernels.sh` — launcher; `#SBATCH --output=` cannot
    expand `$SCRATCH`, so `--output` is passed on the command line where the
    shell can, with the mkdir in the same place.

N factors are **per tracer**, spanning each one's own design box — BGS 0.45–1.60,
QSO 0.28–1.25, ELG2 0.45–1.35 against 0.35–1.50 for the LRG bins. A single
hardcoded list sampled outside some boxes while missing the edges of others.

Checkpointing is genuine and per-row: thecov initialises `WinKernel` to NaN,
fills one k-bin row at a time, saves after each, and on reload skips rows that
are no longer NaN. A task killed at bin 20 of 36 resumes at bin 20, so a
`TIMEOUT` can simply be resubmitted.

### What the smoke test caught, and the argument for running one

A single interactive job before the array found four things, every one of which
would have hit all 30 tasks:

  - `compute_window_kernels` crashed on `kmin=None`: the kernels-only path never
    called `set_kbins`, which the combined script had done implicitly via
    `GaussianCovariance`. It failed AFTER loading the randoms, so each task
    would have burned an allocation to reach it.
  - the CFS path was a guess and wrong twice over — missing `public/dr1` and
    capitalising `DR1` where the catalogs path is lowercase. §50 had the real
    one recorded.
  - the environment was guessed wrong twice: the DESI stack has numpy and fitsio
    only, `~/.conda/envs/emulator` has numpy and cosmoprimo only. The cosmodesi
    environment has all six **including thecov**, with nothing to install.
  - the completeness guard tested for all-zero rows when thecov's sentinel is
    NaN. `isfinite` caught the real case so behaviour was correct, but the test
    was premised on a misreading of code that was never read.

Three of those were only discoverable by running it somewhere real. The
verification that mattered most was free: the smoke run's per-file random counts
(13,248,857 / 13,251,505 / 5,432,939 / 5,435,725) matched the local copy
**exactly**, so CFS and `~/data/desi/lss_dr1` are the same data and the local
LRG2 line is comparable with the remote tracers. `alpha`'s numerator, 300,168,
independently matches `ntracers('BGS','dr1')` = 3.0e5.


## §108 — the factor tracks DENSITY, not geometry: §106 found half of it

§107 left the per-tracer window factor as the open question and moved the grid
to NERSC. All 36 (tracer, N) kernel sets are now computed and local, and the six
tracers at N=1.0 answer it. **The answer is not the one §106 implies.**

`bao/window_factor_per_tracer.py` hands both codes the identical REPT P0/P2/P4
for each tracer, so the theory cancels and `ours/thecov` isolates the treatment.

```
tracer       V  nbarP0  w_fkp  cov l=0  cov l=2   sigma
   BGS    0.94    2.26   0.32    3.363    3.600   1.403
  LRG1    1.79    3.71   0.22    3.811    4.324   1.450
  LRG2    2.77    3.71   0.22    3.789    4.399   1.443
  LRG3    5.73    1.99   0.32    3.114    3.535   1.364
  ELG2   12.39    0.68   0.66    1.701    1.837   1.051
   QSO   32.29    0.17   0.86    1.787    1.809   1.216

  spearman(factor, volume) = -0.771
  spearman(factor, nbarP0) = +0.886
```

Sorted by n̄P₀ the factor is monotonic apart from a 5% inversion between the two
sparsest bins: 0.17→1.79, 0.68→1.70, 1.99→3.11, 2.26→3.36, 3.71→3.79, 3.71→3.81.
Sorted by volume it is not monotonic at all — LRG3 is the third-largest volume
and the *fourth*-largest factor, and it was LRG3 that first broke the pattern.
The volume correlation is largely induced, because in DR1 the sparse tracers are
also the big-volume ones.

§105 named exactly this ambiguity and it went untested: `SurveyGeometry` supplies
the survey window AND its own multi-slice FKP weighting, while
`fkp_analytic_cov` does the weighting from n(z) slices and omits the window. §106
measured the combined ratio on ONE tracer and attributed all of it to the window.
Density is the axis that separates them, and it says the weighting dominates.

### The factor does not extrapolate to 1

Plot it against `w_fkp` rather than n̄P₀ and one thing stands out. As w → 1 — the
regime where FKP weighting is barely doing anything — the factor does not
approach 1. It flattens at **~1.7–1.8**: QSO sits at w = 0.86 and still shows
1.79.

```
  w_fkp -> 1      factor -> ~1.8
  w_fkp = 0.22    factor  = 3.8
```

Read at the time as a ~1.8× window floor multiplied by a separable
density-dependent FKP/slicing term, with §105 and §106 each owning one. The
I-integral audit below kills the separable reading: our FKP integrals are right
to ≤3%, so there is no independent slicing term. The floor and the rise are both
inside the window treatment. The measurement stands, the decomposition does not.

### The DESI cross-check closes, and this is the strong evidence

Dividing §103's measured data-covariance excess by today's factor:

```
tracer   ours/DESI   ours/thecov   thecov/DESI
BGS          2.709         3.363          0.81
LRG1         4.317         3.811          1.13
LRG2         3.858         3.789          1.02
LRG3         3.262         3.114          1.05
ELG2         1.184         1.701          0.70
QSO          1.187         1.787          0.66
```

**Per-tracer spread collapses from ×3.65 to ×1.71.** §103 called the structured
covariance error "the one finding in §94–§103 that has to be resolved rather than
recorded", precisely because it depends on n̄ and therefore on N_tracers, the
emulator's own design axis. Computing the covariance thecov's way removes most of
it. Two independent codes converging on DESI's covariance across a 34× volume
and 22× density range, from a starting spread of 3.65×, is about as direct as
attribution gets: `fkp_analytic_cov` is wrong, and wrong in a density-dependent
way.

### One bookkeeping gap, still open

§106 measured `thecov/EZmock` = 0.721 for LRG2 directly. The table above implies
1.02 for the same tracer — a 1.4× disagreement between two routes to the same
quantity, most likely k-range or binning between
`validate_thecov_survey_lrg2.py` and `compare_to_desi`'s data-covariance path.
**Until that is reconciled the absolute level of the `thecov/DESI` column is not
quotable, only its much-reduced spread.** The spread is the load-bearing result
and is insensitive to a common scale factor.

### What it costs in σ, propagated

Folding the σ column into §103's target ratios (propagated from two scripts, not
directly measured):

```
tracer   P/D, our C   P/D, corrected
BGS           0.765            0.545
LRG1          1.103            0.761
LRG2          0.931            0.645
LRG3          0.764            0.560
ELG2          0.639            0.608
QSO           0.791            0.651

median        0.778            0.627
spread        x1.73            x1.40
```

Agreement gets worse and more uniform — §103's prediction exactly. The
compensation between an inflated covariance and a too-tight Fisher is removed,
leaving one roughly uniform over-tightness. That is the shippable failure mode:
the emulator's target is the Fisher pipeline, not DESI's published values, and a
uniform offset can be documented where an n̄-dependent one cannot.

### The FKP integrals were the obvious suspect and they are CLEAN

The factor is density-dependent, so the first suspects were the FKP integrals
carrying the highest powers of n and w: I_44 (n⁴w⁴), I_34, I_24 (w⁴), all built
from n(z) slices. §104's 0.02% agreement cannot exonerate them — that test used a
single uniform slice, which cancels w entirely — and §105's I_44/V_eff check was
against our own n(z), not an independent implementation. So the one thing the box
validation structurally could not see looked like the one thing implicated.

`bao/i_integral_audit.py` tests it directly. The two codes build the same
quantity from different objects:

```
ours     I_ij = sum_slices V_i n_i^i w_i^j            n(z) only
thecov   I_ij = alpha * sum_randoms NZ^(i-1) WEIGHT_FKP^j WEIGHT
```

which agree in the continuum limit only if the selection function is uniform
across the footprint at fixed z — and it is not, since completeness, tiling and
imaging weights vary on the sky while our slices use the sky-AVERAGED n at each
z. The prediction was that I_44 and I_34, being high moments of n, would feel
that variance and ours would come out low.

```
tracer     I22     I44     I34     I24   cov(I)  measured  residual
   BGS   1.028   1.037   1.032   0.964    0.973     3.363     3.456
  LRG1   1.020   1.032   1.011   0.936    0.980     3.811     3.888
  LRG2   1.020   1.032   1.011   0.936    0.980     3.789     3.866
  LRG3   1.029   1.033   1.033   0.999    0.972     3.114     3.204
  ELG2   1.291   1.124   1.355   1.303    0.775     1.701     2.195
   QSO   1.011   0.989   1.007   1.014    0.989     1.787     1.808
```

`cov(I)` is the covariance ratio the integrals alone predict, via the combination
the covariance actually consumes, (I_44 P² + 2 I_34 P + I_24)/I_22², at the FKP
pivot. **Substituting thecov's integrals into our formula moves our covariance by
≤3% on five of six tracers.** None of the 3.8× is there. The hypothesis was
clean, specific, and wrong.

### So it is the window after all, and §106 is rehabilitated in kind

The residual — measured factor divided by the I-integral prediction, i.e. what
the windowed kernel contraction contributes — is **monotonic in n̄P₀ with no
exceptions**:

```
n̄P0    0.17   0.68   1.99   2.26   3.71   3.71
resid   1.81   2.20   3.20   3.46   3.87   3.89
        QSO    ELG2   LRG3   BGS    LRG2   LRG1
```

Removing the I-integral part *cleaned up* the ordering, eliminating the 5%
ELG2/QSO inversion in the raw factor. So the discrepancy lives entirely in the
windowed kernel machinery, and it is density-dependent because the FKP weights
enter the kernels themselves — which §107 measured independently as the kernels'
~9% N-dependence.

**This restores §106's attribution in kind while keeping §108's correction in
degree.** It is the window. What §106 got wrong was treating one dense tracer's
3.8 as the window factor, when the effect runs 1.8–3.9 across the sample and the
dense bins sit at the top of that range. The earlier framing in this entry — a
1.8× window floor times a separable ~2.1× FKP/slicing factor — does not survive:
the density dependence is not separable from the window, it is inside it.

### ELG2's n(z) slices disagree with its randoms, separately

One real bug did fall out. ELG2's I_22 is high by 29%, I_34 by 35%, I_24 by 30%,
where every other tracer agrees to 1–3%. The errors partially cancel in the
covariance combination (`cov(I)` = 0.775) but do not vanish. This is our n(z)
slices disagreeing with the randoms for one tracer, it is independent of the
window question, and ELG2 is already the bin §103 flagged as one of the two
"clean" measurements — which it is not, if its normalisation is off by a quarter.

> **CORRECTED (§121).** The numbers stand; "one tracer" and "bug" do not.
>
> It is not a bug, and it is not about the tables. The slice sum evaluates
> `sum_i V_i n_i^a w_i^b` with `n_i` a per-slice MEAN density, where the
> integrals want `int dV n^a`. Since `<n>^a != <n^a>` that biases the moments
> however well n(z) itself is measured — a property of the construction, not of
> any tracer's data.
>
> **The n(z) tables are correct, ELG2 included.** Against the randoms' own `NZ`,
> under the weighting the tables are built to (`WEIGHT x WEIGHT_FKP`):
>
> ```
> BGS 0.9997   LRG1 1.0000   LRG2 1.0000   LRG3 0.9987   ELG2 0.9996   QSO 1.0000
> ```
>
> A first draft of this correction claimed a 4.4-10% per-tracer gap ordered by
> fibre completeness. That was `WEIGHT`-only weighting in the COMPARISON, not a
> defect in the tables — and it reproduced the 4.765% the pipeline notes already
> record for exactly that mistake. Their real validation is external and
> unchanged: through DESI 2024 III Eq. (2.1) they give DESI's published z_eff to
> 0.062%.
>
> A separate strand of this entry's reading was also wrong, and it recurred
> twice: `nbar_file/NX` running 0.99 on five tracers and 0.825 on ELG2 is NOT
> evidence of a broken ELG2 table. `nbar_file` is `Nbin_file / Vol_bin_file`, a
> volume average over the nominal footprint; `NX` is the local density. §54
> measured that gap at 0.63–1.01 per tracer and §85 moved the covariance onto
> `NX` because of it — recording ELG2's shift as **1.173** against 1.003–1.020
> elsewhere, worth −8 to −12% on its sigma. So 0.825 is §85's own measurement,
> already corrected, sitting in a column production no longer reads. The stale
> docstring on `_load_nz_slice_fractions` calling `nbar_file` "the actual local
> density ... suitable for FKP weighting" is what kept this alive; fixed in
> §121.
>
> Fixed where it mattered: `_fkp_integrals` takes `tracer_bin` and integrates
> over the randoms instead. That is a correctness fix in a DIAGNOSTIC path —
> production reaches its covariance through `ObservablesCovarianceMatrix` and
> `windowed_gaussian_cov`, never through `fkp_analytic_cov`, and the six-tracer
> table is bit-identical before and after.
>
> **Nothing remains open on ELG2's n(z).** Of the three things this paragraph
> and its successors treated as one ELG2 defect: the integral discrepancy is the
> construction (fixed above, diagnostic path only); `nbar_file/NX = 0.825` is
> §85's already-corrected volume-average-vs-local-density gap; and the density
> itself is right to 0.04%. ELG2 is a clean tracer.
>
> Three separate stories were built here on measurement artifacts before that
> was established. The recurring failure was comparing against a quantity whose
> definition had not been checked — the old `nbar_file`, then the wrong random
> weighting — rather than against the validation the pipeline already had.

### A recorded near-miss on the three-tracer reading

With only BGS, LRG1 and LRG2 in hand the factor looked flat (3.36–3.81, ×1.13)
and was read as evidence for a normalisation or convention mismatch. All three
sit in the same regime — n̄P₀ of 2.3–3.7, and ours/DESI of 2.7–4.3 — so a flat
factor there is consistent with every hypothesis and discriminates none. LRG3
inverted the volume correlation and ELG2/QSO settled it. The lesson is the same
one §106 records about elimination chains: three points inside one regime are not
a test, however clean they look.

A power law fitted to the first four points, factor ∝ (1+n̄P₀)^0.45, reproduced
them to 4% and predicted ELG2 ≈ 2.4 and QSO ≈ 2.1. Measured: 1.70 and 1.79. The
ordering held, the functional form did not — the factor saturates rather than
continuing to fall.

### LRG1's non-positive-definite warning is thecov's asymmetry, not bad kernels

thecov reported "worst of 4 negative eigenvalues is -1.30e+04" for LRG1 and not
for BGS or LRG2. Its kernels are clean (5000 kmodes, zero NaN, 36/36 rows), and
after the symmetrisation every measurement here already applies:

```
tracer    lmin/lmax  n<0     asym   cond(sym)   d(sigma) on clipping
   BGS    3.457e-05    0   0.0288   2.893e+04                 0.00%
  LRG1    5.072e-06    0   0.0165   1.972e+05                 0.00%
  LRG2    3.528e-06    0   0.0335   2.835e+05                 0.00%
```

Zero negative eigenvalues, and LRG1 is *better* conditioned than LRG2 and the
*least* asymmetric of the three. The warning is thecov's own check running on
its raw estimator, which §106 already noted is ~7.5% asymmetric. Symmetrising is
standard; the reported ratios are unaffected.

### Operational notes for the next grid

Per-row kernel cost on Perlmutter, measured:

```
tracer   kernel width   randoms   min/row
LRG3               63     11.5M       9.0
ELG2               81     ~21M       ~21
QSO                93     25.4M      29.2
```

Cost goes as **kernel width × randoms count** — 29.2/9.0 = 3.24 against
(93/63)×(25.4/11.5) = 3.26. Use it to size wall times: a full 36-row QSO run is
~17.5h, which **exceeds Perlmutter's 12h regular-QOS ceiling**, so QSO can only
ever complete across two submissions. Per-row checkpointing makes that fine, but
it must not be assumed away.

`nersc_thecov_kernels.sh` exported `OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK` while
`SurveyGeometry(nthreads=N)` forks an N-process pool — so 128 workers each
inherited a 128-thread BLAS entitlement on a 128-core node. NERSC came out ~3.3×
less efficient per core than the 64-core local box, consistent across the LRG3
and QSO comparisons independently. Now pinned to 1, with the worker count passed
separately via `--nthreads`.

Transfers truncated silently twice, and neither file size nor an
apparently-successful GUI SFTP session caught it — `tar -tvf` did, and the local
health check did. `window_factor_per_tracer._geometry` now refuses a kernel with
any NaN row rather than contracting a partial checkpoint into a finite, wrong
ratio; LRG3 and ELG2 were sitting at 12/36 and 26/36 when it was added. Prefer
`rsync -aP` over a DTN to tar-over-SFTP: partial transfers resume, and a failure
costs one file rather than the whole archive.


## §109 — the covariance gap is identified: window + SSC, and it was never the σ gap

§108 attributed the discrepancy to the window and left three things unexplained.
All three are now resolved or localised, and the conclusion is stronger than §108
allowed: **for the dense bins the covariance question is closed.**

### The like-for-like comparison that never existed

`--check cov` has printed, since §56, that its ratios are not interpretable —
ours is unwindowed and nearly diagonal (off/diag ~ 0.005) while DESI's is the
covariance of a window-convolved estimator (nearest-neighbour ~ 0.6), so dividing
them element-wise divides two different objects. That was correct, and the fix
was never a correction to the ratio; it was a **third series**.
`shapefit/cov_three_way.py` adds it, on the identical 72×72 grid.

```
 tracer  ours/DESI  win/DESI   nn ours     win    DESI   |corr| ours    win   DESI
    BGS      2.536     0.703     0.054   0.442   0.514         0.039  0.027  0.072
   LRG1      3.965     0.931     0.047   0.529   0.550         0.034  0.030  0.073
   LRG2      3.610     0.865     0.037   0.533   0.548         0.027  0.031  0.070
   LRG3      2.980     1.018     0.021   0.461   0.480         0.017  0.024  0.062
   ELG2      1.139     0.685     0.004   0.361   0.379         0.007  0.019  0.042
    QSO      1.159     0.675     0.000   0.173   0.199         0.002  0.008  0.034
```

The diagonal goes from ×3.48 spread to ×1.51. But the **nearest-neighbour column
is the load-bearing result**: our covariance has essentially no adjacent-bin
correlation (0.000–0.054), DESI's runs 0.199–0.550, and the windowed version
reproduces DESI's to **3–14% on every tracer**, including the ordering across
tracers. That is shape, not scale. A normalisation error cannot produce it and
neither can a tuned factor, which is what makes it qualitatively better evidence
than any diagonal ratio in §94–§108.

### §106's 0.721 was the Kaiser number

§107 found that `validate_thecov_survey_lrg2._fiducial_multipoles` ran **Kaiser**
P into the covariance and fixed it, arguing the ratios were unaffected "because
they share the P, so it cancels". True of `ours/thecov`. **False of
`thecov/EZmock`**, because EZmock is a fixed mock that does not move when our P
does — and §106's headline comparison was exactly that one.

Propagating §107's own number: σ low by 1.096 → covariance low by 1.096² = 1.20.
Re-running the script on REPT:

```
  ell=0  ours/thecov 3.789   thecov/EZmock 0.865   ours/EZmock 3.307
  ell=2  ours/thecov 4.399   thecov/EZmock 0.974   ours/EZmock 4.298
```

0.865/0.721 = **1.1997** against 1.20 predicted, and 0.865 matches
`cov_three_way`'s independent value to three digits while `ours/thecov` = 3.789
reproduces `window_factor_per_tracer` exactly. The 1.4× "bookkeeping gap" §108
flagged was this, and it is closed — as an error in §106's number, not today's.

### The residual deficit is SSC, not the trispectrum

§106 read the `thecov/EZmock` k-trend as the trispectrum. On REPT the trend is
0.949 → 0.823 (factor 1.15, not 1.76), and the quadrupole sits at **0.974** — a
deficit that is monopole-specific and nearly flat is the wrong shape for the
trispectrum, which grows with k and does not single out ℓ=0.

It is the right shape for super-sample covariance, which is a mean-density
modulation and therefore predominantly monopole. thecov's `GaussianCovariance`
excludes SSC; EZmock contains it; **our own pipeline already computes it.** Our
`C_SSC/C_gauss` for LRG2 is 0.0703 at ℓ=0 against 0.0026 at ℓ=2 — a 27:1
multipole ratio — and rises from 0.004 to 0.15 across the k range. Folding it in:

```
   k     thecov/EZ   1+SSC/G    +SSC
 0.022      0.563     1.004     0.565
 0.048      0.949     1.016     0.964
 0.073      0.946     1.036     0.980
 0.098      0.909     1.064     0.967
 0.123      0.831     1.082     0.899
 0.148      0.871     1.123     0.978
 0.173      0.773     1.140     0.881
 0.198      0.823     1.170     0.963
```

**Gaussian + window + SSC reproduces DESI's LRG2 covariance to ~4%, flat in k,
in both multipoles** (ℓ=0 → 0.964, ℓ=2 → 0.974). The genuine trispectrum
residual is ~4%, not the ~45% §106 claimed.

> **WRONG NORMALISATION — see §111.** The `1 + SSC/G` factor above used the
> **unwindowed** G. Once the Gaussian is windowed it is 3.8x smaller, so the
> SAME `C_SSC` goes from 9.3% of it to 35.7% (measured on LRG1). The corrected
> statement is that adding our SSC to the windowed Gaussian **overshoots**:
> C_total windowed sits at 1.289 of DESI where the bare windowed Gaussian sits
> at 0.936, and the nearest-neighbour correlation goes 0.531 -> 0.601 against
> DESI's 0.550. `_ssc_cov` is an unwindowed construction (sigma_b^2 R R^T with R
> from the unconvolved theory) and pairing it with a windowed Gaussian is the
> same inconsistency §19 describes for derivatives. The ~4% trispectrum residual
> claimed here is not established; what is established is that the bare windowed
> Gaussian matches DESI to 0.936 on the diagonal and 0.531 vs 0.550 on the
> nearest-neighbour.

This is a consistency argument, not an independent calculation: the SSC folded in
is OURS, not thecov's. thecov ships `SuperSampleCovariance` and the cached
geometries should carry the window power it needs, so closing that is one run.

### The per-tracer spread is our P, not the covariance

§108 read the LRG bins running high (0.865–1.018) against BGS/ELG2/QSO
(0.675–0.703) as a split by tracer type, with no mechanism. It is not a split by
type. It is our theory error, which `--check pk` has been reporting all along:

```
tracer   P0 ours/DESI   f_CV   g = (r·f + 1−f)²   win/DESI   w/g
  BGS          0.885   0.693              0.847      0.703  0.830
 LRG1          1.049   0.788              1.079      0.931  0.863
 LRG2          0.950   0.788              0.923      0.865  0.937
 LRG3          1.165   0.666              1.232      1.018  0.827
 ELG2          0.990   0.405              0.992      0.685  0.691
  QSO          0.791   0.145              0.940      0.675  0.718

  spearman(P0 ratio, win/DESI)           = +0.829
  excluding ELG2 (known I-integral bug)  = +1.000
```

**Rank correlation is perfect once ELG2 is set aside**, and ELG2 is precisely the
tracer §108 found has a 29–35% n(z)-slice error. LRG3 is not an anomalous
covariance: our P is 16.5% high there, which inflates the CV term ~23% and pushes
the ratio above 1. Nothing about the LRG bins is special.

What survives is smaller and different in kind: dividing out the P effect tightens
×1.51 to ×1.36, and the residual splits by **density** — LRG bins 0.83–0.94,
ELG2/QSO 0.69–0.72. SSC cannot rescue the sparse end (QSO's SSC is 0.08% of its
Gaussian against a 28% deficit), so that is the shot-noise-dominated regime where
α_SN lives, and `feedback_no_analytic_nongaussian`'s reasoning still applies there.

### A bookkeeping distinction that has to be stated

`window_factor_per_tracer` compares the **bare Gaussian** (`fkp_analytic_cov`)
against thecov. `cov_three_way` compares the production **`C_total`**, which is
Gaussian + SSC:

```
C_gauss  8.8706e+04
C_SSC    6.2246e+03    +7.0%
C_total  9.4930e+04
```

So §108's 3.789 and today's implied 4.17 (= 3.610/0.865) are not the same
quantity. Neither is wrong; quoting one for the other is.

The other small offset §108 flagged — `cov_three_way`'s ours/DESI of 3.610
against §103's 3.858 for LRG2 — is the same species and now resolved: `--check
cov` reports **median over both multipoles** (3.858) while `cov_three_way`
reports **ℓ=0** (3.610, against 4.240 at ℓ=2). Both correct, differently defined.

### And §44's claim, which made the window unaskable

`check_cov` printed, from §44 until this entry, that "the FKP covariance on the
observable grid already IS the covariance of the window-convolved estimator
P-hat". §108 refutes it outright: ours carries no window, is 1.7–3.8× high, and
has nearest-neighbour correlation 0.005 where a window-convolved estimator has
0.5. That claim is the reason the omission survived §44–§105 — it did not merely
fail to find the window, it asserted the window was already there, which makes
the question unaskable rather than merely unanswered. §105 could then eliminate
"every ingredient" without the window ever appearing on the list.

§44's *operational* warning does survive, and both are now printed: `--check
window` post-multiplies W onto a covariance already built on the observable grid,
convolving twice and suppressing the variance by ~5/M_eff. The correct route is
building the windowed covariance from survey kernels, not post-multiplying.

### Status: what is closed and what is not

Closed:

  - the discrepancy is the missing window (§108), size 1.7–3.8× and monotonic in
    n̄P₀, with our FKP integrals clean to ≤3%
  - the windowed covariance reproduces DESI's correlation structure to 3–14%
  - Gaussian + window + SSC = 0.96 of DESI for LRG2, flat in k, both multipoles
  - the per-tracer spread is our P (ρ = +1.000 excluding ELG2)

Open, in priority order:

  1. **the sparse-tracer deficit** — ELG2/QSO ~0.70 after the P correction, SSC
     negligible; α_SN regime
  2. **the lowest-k bin**, 0.563 against ~0.96 elsewhere. NOT SSC (0.4% there).
     Leading candidate is the local-average / integral-constraint term: thecov's
     SSC carries a `sigma10x10` piece our `C_SSC` appears to lack, and ours grows
     with k where that term is largest at k → 0
  3. **thecov's own SSC never run** — one job settles both 2 and the caveat above
  4. **ELG2's n(z) slices**, 29–35% off its randoms

### And the covariance was never the σ gap

The audit's real product is a separation. Adopting the windowed covariance moves
the σ scorecard from median ~0.78 to ~0.63 and collapses the spread ×1.73 → ×1.40.
What is left is a roughly **uniform ~35% over-tightness in the Fisher**, which no
covariance change touches — §103 said this and it survives every measurement
since.

That distinction is the whole point. A uniform offset is shippable: the emulator's
accuracy target is the Fisher pipeline, not DESI's published values. A structured,
n̄-dependent covariance error was not, because n̄ is the emulator's design axis and
the error would have propagated into the training labels. **The audit converted an
un-shippable problem into a shippable one, and the remaining σ question is a
likelihood problem, not a covariance problem.**

Ready for an integration branch. The kernels exist for all 36 (tracer, N);
frame-fix at fiducial costs 2.96% at the design-box edge and interpolation was
measured worse (§107); the assembly from cached kernels takes minutes.


## §110 — thecov miscounts the first bin's modes, and it costs 12% on σ(m)

§109 left the lowest-k bin as the one unexplained feature: windowed/DESI = 0.563
there against ~0.96 across the rest, in both multipoles, on all six tracers,
with the high-k edge clean. It is a bug in `thecov`, it is in the inputs rather
than the analysis, and it was found only because the bin turned out to matter.

### First, it matters: that bin carries 25% of σ(m)

Before chasing it, the weight was measured — drive the bin's variance to
infinity, which is the correct way to drop a correlated data point (as C_ii → ∞
every (C⁻¹)_ij involving i → 0 and the rest tends to the inverse of the
sub-covariance):

```
tracer   cov      qiso       qap  f_sigmar         m
   BGS   win   +0.13%   +3.64%   +6.35%  +24.58%
  LRG2   win   +0.10%   +2.68%   +5.22%  +25.42%
   QSO   win   +0.51%   +5.03%  +10.26%  +28.13%
```

`m` is a broadband tilt, so it is measured on the k lever arm and the longest
lever needs the lowest bin. **qiso barely notices it (≤0.5%); m is 25%.** The
expectation going in was the opposite — that bin carries the largest variance in
the matrix and is correspondingly down-weighted — which is why it was measured
rather than assumed.

### The bug

`thecov.math.sample_kmodes` splits its k range into a cube-enumerated region and
a shell-approximated one at `k_shell = max((k_shell_approx - kmin)//dk*dk + kmin,
kmin)`, and the cube enumeration is anchored on `kmin`. When `kmin` is not that
enumeration's natural start, the FIRST bin's mode count is wrong:

```
      k   kmin=.02   kmin=.01   ratio   analytic  .02/ana
 0.0225      51120      31746   1.610      31809    1.607
 0.0275      47814      47814   1.000      47517    1.006
 0.0325      66378      66378   1.000      66366    1.000
 0.0425     113674     113674   1.000     113490    1.002
```

The analytic count `V k² dk / 2π²` arbitrates without reference to DESI: at
~3×10⁴ modes the discreteness fluctuation is far below a percent, and every bin
above the first reproduces it to ≤0.6%. **51120 is wrong; 31746 is right.**

`compute_window_kernels` then does
`WinKernel[i, k2] /= Nmodes[i + k2 - delta_k_max]`, so the row is divided by the
inflated count — and the modes sampled for that bin differ too, which is why the
kernel moves by 1.90× rather than the 1.61× of Nmodes alone. Because the
division is by the **partner** bin's count, the contamination is not confined to
one row:

```
      k   wtd|rel| .02 vs .01
 0.0225                 0.61
 0.0275                 0.18
 0.0325                 0.06
 0.0425                 0.018      <- noise floor
```

Every off-diagonal element coupling *to* bin 0 is corrupted, in whichever row it
sits.

### The fix, and why it is not "padding"

Build the kernels from `kmin = 0.01` and slice the fit range from 0.02, so the
miscounted bin falls outside the fit. Its diagonal error and its off-diagonal
couplings then leave together — **dropping only the corrupted diagonal would not
have been enough.**

Converged, verified rather than assumed:

```
  diag ratio kmin0.01 / kmin0.005:  median 0.9995   range 0.976-1.030
  first bin:                        0.9999
  sigma_qiso +0.10%  qap +0.21%  f_sigmar -0.18%  m +0.11%
```

All four σ agree to ≤0.21% between two and three bins of padding, and the term-0
kernel ratios scatter ±0.4% in BOTH directions across six bins — Monte Carlo
noise between independent 5000-kmode draws, not residual drift. Two bins is
enough.

### What it costs, measured

```
                              sigma_m   vs DESI covariance
windowed, miscounted bin      0.05764        -2.8%
windowed, corrected           0.06464        +9.0%
DESI covariance               0.05929           --
```

**+12.14% on σ(m)**, and essentially nothing on the other three — the same
signature as the weight test.

### It makes DESI agreement WORSE, and that is not an argument against it

σ(m) goes from 2.8% below DESI's covariance to 9.0% above. Two errors were
cancelling: the miscount suppressed the bin, the low-k overshoot inflated it.

Keeping a known-wrong mode count because it happens to land near DESI is exactly
what `feedback_no_fudge_factors` exists to prevent — tuning to DESI's answer via
a broken intermediate. The analytic count settles this without reference to DESI
at all. What the worsening does tell us is that **the +27% overshoot at k=0.0225
is real, converged, and now unmasked**, and it is the remaining blocker on v4.

### A correction to how this was diagnosed

The first explanation offered was that the window convolution at the first bin
needs modes below kmin which thecov zero-pads (`geometry.py:849` does set
out-of-range partners to zero). It was wrong, and the user's scepticism — that
extending the range was ad hoc if nothing in thecov or DESI documents it — is
what forced the check. `_get_cosmic_variance_term` shows
`Cov(ik,jk) = WinKernel[ik, jk-ik+delta_k_max] · P[ik] · P[jk]`, so the diagonal
uses only `WinKernel[ik, delta_k_max]` and the zeroing can only touch
off-diagonal elements that are not in the matrix. **It cannot change the
diagonal, which is what moved.** The empirical fix was right for the wrong
reason for several steps.

### Guards, because nothing downstream can see this

A kernel set on the wrong grid has the right shape, no NaN, the requested
`kmodes_sampled`, and is positive definite. It is silently wrong in one row.

  - `thecov_kernels.validate_kernel_grid` — shared checker: kmax/dk exact,
    kernel kmin at least one bin below the fit's. `strict=False` warns, for
    diagnostics that deliberately reproduce §108/§109 (whose factors are medians
    over 36 bins and do not move on one bin).
  - `thecov_kernels.py` — `--kmin` now defaults to **0.01**, with `--fit-kmin`
    asserted against it **before the randoms are read**, not after 1–8h of
    compute (the §107 `set_kbins` lesson).
  - `nersc_thecov_kernels.sh` — the completeness guard now checks
    `(kmin, kmax, dk)` as well as `kmodes_sampled`, so a cached file on the old
    grid is recomputed rather than reused.
  - `window_factor_per_tracer`, `cov_three_way` — warn with the consequence
    named ("σ(m) comes out ~12% low with no other symptom").

Worth reporting upstream: it fires whenever a user's kernel `kmin` equals their
fit range's lower edge, which is the natural way to use the code.


## §111 — the SSC term does not survive windowing, and two plotting bugs

Integration on `shapefit-windowed-covariance`: `bao/windowed_cov.py` assembles
the windowed covariance from cached kernels, `build_shapefit_likelihood` gains a
`windowed_cov` flag (default False, nothing calls it True yet). Validated on
LRG1, the only tracer with kernels on the corrected kmin=0.01 grid.

### It works, and against DESI's covariance it is a large improvement

```
                   qiso      qap  f_sigmar        m
  ours, unwindowed  1.502    1.550     1.431    1.402
  ours, windowed    1.058    1.085     1.034    1.090
```

40-55% above DESI's covariance down to 3-9%, holding theory, derivatives and
marginalisation fixed. Windowing shrinks our sigmas by 0.70-0.78 — the ~30%
§107/§108 predicted. The unwindowed column reproduces `--check sigma` exactly and
the windowed one reproduces §110 to 0.1%, so the wiring is faithful.

### But the SSC term is the wrong size once the Gaussian is windowed

`C_SSC` is identical in both builds — it is built from the theory and sigma_b^2,
independent of the Gaussian — so its RELATIVE weight jumps when the Gaussian
shrinks:

```
C_SSC / C_gauss   unwindowed   0.093
C_SSC / C_gauss   WINDOWED     0.357
C_gauss unwindowed / windowed  3.827
```

Consequences on the LRG1 data covariance, all three series like-for-like:

```
              ours/DESI  win/DESI   nn ours    win   DESI
with SSC          3.965     1.289     0.047  0.601  0.550
Gaussian only     3.593     0.936     0.000  0.531  0.550
```

**The bare windowed Gaussian matches DESI on both axes — 0.936 on the diagonal,
0.531 against 0.550 on the nearest-neighbour. Adding our SSC overshoots both.**
A rank-1 outer product is maximally correlated, so an SSC that is too heavy
inflates the correlation as well as the variance, and it does: 0.601 past 0.550.

`_ssc_cov` is an unwindowed construction — `sigma_b^2 R R^T` with R built from
the unconvolved theory. The estimator's SSC should be window-convolved like
everything else. Pairing a windowed Gaussian with an unwindowed SSC is the same
inconsistency §19 documents for derivatives, in the other term.

**This invalidates §109's headline.** That entry folded SSC in as `1 + SSC/G`
using the unwindowed G (1.07-1.17 instead of ~1.36) and concluded "Gaussian +
window + SSC = 0.964, flat in k, ~4% trispectrum residual". The flatness followed
from the same error. §109 is annotated in place.

It also **promotes thecov's `SuperSampleCovariance` from optional to blocking**.
The open question is whether the windowed SSC is ~9% or ~36% of the windowed
Gaussian, and our term cannot answer it because it does not know about the
window. The b2/g2 input problem (`feedback_no_analytic_nongaussian` reason 1)
is now the price of an answer rather than a reason to defer.

### Two plotting bugs, both silent

`cov_three_way` compared `ours` = C_total against `win` = the bare windowed
Gaussian — with-SSC against without-SSC. Small next to 3.8x, but it is the same
class of error the script exists to fix on the window axis, and §109's table came
from it. Now `--no-ssc` applies to both series or neither.

Worse: after §110 made `_geometry` prefer the corrected 38-bin kernels,
`wf._thecov_cov` still called `set_kbins` on the 36-bin FIT grid. thecov then
paired fit bin i with kernel row i — k=0.0225 against the row for k=0.0125,
offset by exactly the padding. **Nothing errors; the shapes still work.** It read
win/DESI = 1.130 where the correct value is 0.936. `cov_three_way` now assembles
through `windowed_cov.windowed_gaussian_cov`, which owns the slicing, so there is
one implementation of the grid offset rather than two.

A standalone `windowed_lrg1_compare.py` was written and deleted before commit: it
reimplemented `cov_three_way._plot_matrix` and `comparison_plots.plot_covar_matrix`
badly (no residual row, no subset_tag). §100/§101 were both about plot
proliferation; a fourth path is the wrong direction.


## §112 — SSC is rank one, so it barely reaches the targets; drop it when windowed

§111 called the SSC question blocking for v4. It is not, and the reason is
structural rather than numerical.

### The measurement

LRG1, all four covariance choices through the same Fisher:

```
DATA covariance          diag/DESI  mean|corr|     nn
windowed Gaussian only       0.936       0.030  0.531
+ thecov SSC (b2=g2=0)       0.937       0.031  0.531
+ thecov SSC (PBS)           0.937       0.031  0.531
+ our SSC                    1.289       0.117  0.601
DESI                         1.000       0.073  0.550
ours unwindowed (production) 3.965       0.034  0.047

TARGET sigmas / DESI          qiso     qap  f_sigmar       m
windowed Gaussian only       1.056   1.085     1.033   1.090
+ thecov SSC                 1.057   1.085     1.033   1.090
+ our SSC                    1.058   1.085     1.034   1.090
```

**The SSC choice moves the data covariance by 38% and the targets by 0.2%.**

`C_SSC = sigma_b^2 R R^T` is **rank one** and broadband. The Fisher then Schur-
marginalises over 11 nuisances, several of which (`sn0p`, `alpha0p`, `alpha2p`)
are themselves smooth broadband shapes, so a rank-one broadband addition is
nearly degenerate with directions already being marginalised away. The
marginalisation absorbs it.

That also explains, retroactively, why SSC never surfaced as important anywhere
in §94–§110: for the compressed parameters it is not.

### Where the truth sits, from DESI

The bare windowed Gaussian is 0.936 of DESI, so closing that needs +6.8% of the
windowed Gaussian — and that is an UPPER bound on SSC, since the trispectrum is
in DESI's number too.

```
ours      35.7%    ~5x too LARGE
thecov     0.04%   ~170x too SMALL
truth     <=6.8%
```

**Both calculations are wrong, in opposite directions.** Ours is crude — a
top-hat-sphere sigma_b^2 and a tree-level matter response applied to galaxy
multipoles — and overestimates. thecov's is not the corrective.

### thecov's SSC is not trusted, and the sigma_b^2 check says why not

The ~900x gap between the two is NOT in the background-mode variance:

```
sigma_b^2 OURS    5.10e-06   (top-hat sphere, R_eff = 689 Mpc/h)
sigma_b^2 THECOV  1.37e-05   (against the actual window power)
ratio             0.373
```

They agree to a factor 2.7, and thecov's is the LARGER — so a ~900x smaller
output implies a response ~49x smaller, which is not a plausible difference
between two tree-level calculations. Varying b2/g2 moves thecov's answer by 4x
while the gap is ~900x, which points at a constant prefactor rather than the
kernel. The call also has a known misconfiguration: `_fresh_geometry` passes
`kmax_window=0.02` (copied from `thecov_kernels.py`, where it means something
else), which truncates the sigma_b^2 integral to 57% of its 1/V normalisation —
and that pushes thecov's value UP, the wrong way to explain anything.

So "the windowed SSC is negligible" is the answer that makes the problem
disappear, arrived at with a known bug in the call. Not recorded as a result.

### Decision: no SSC term on the windowed path

`build_shapefit_likelihood(windowed_cov=True)` omits it. We drop a term known to
be ~5x wrong, the data covariance improves from 1.289 to 0.936 of DESI and its
correlation from 0.601 to 0.531 against 0.550, and the labels move 0.2%. The
legacy unwindowed path is untouched and bit-identical — there `C_SSC` is 9.3% of
a Gaussian that is itself 3.8x too large, which is a different regime.

The residual ~7% deficit is the unmodelled non-Gaussian + SSC budget, far
smaller than the 0.66–0.88 `feedback_no_analytic_nongaussian` already accepts for
BAO config space.

**Caveat: LRG1 only.** The rank-one absorption argument is generic but the
sparse tracers have different nuisance degeneracies; re-check on ELG2 or QSO
when their kernels land rather than assuming.

### Four breakages in `bao/windowed_ssc.py`, all from the same cause

The pickled `SurveyGeometry` drops more than the kernels path needed:

  - `_mesh` — so a cached geometry cannot compute a NEW FFT at all, and W10
    (which the Gaussian path never needs) cannot be added to one. The SSC has to
    build a fresh geometry from the randoms.
  - `_randoms` — the SSC normalises by `I('32')/I('22')/I('10')`, all catalogue
    sums, so they come back even when the FFTs are cached.
  - `tqdm` — thecov uses it BOTH as an iterator wrapper and as a context manager
    with `.update()`; a lambda handling only the first fails on the second.
  - `scipy.misc.derivative` is gone from modern scipy, so
    `set_linear_matter_pk`'s callable path is dead; passing arrays makes it use
    an `InterpolatedUnivariateSpline` derivative instead.

Plus one import collision: `import core as sf_core` binds SHAPEFIT's core to
`sys.modules['core']`, and `bao/config_space.py` then does `import core` and gets
the wrong one. Use `compare_to_desi.sf_core`.

Window power is cached to `ssc_windowpower_<TRACER>.npz` (~5 min per tracer to
compute, and `get_window_power_interpolators` short-circuits on reload).


## §113 — the Monte Carlo noise floor, BGS as a second tracer, and the OMP fix measured

### The OMP fix was worth ~45x, not the ~3.3x inferred

> **WRONG — see below.** This compared BGS against LRG3/QSO, not before against
> after. LRG3 on the SAME post-fix array runs ~600 s/row against 540 s/row
> pre-fix: no improvement, possibly marginally worse. There is no evidence the
> `OMP_NUM_THREADS=1` change helped. BGS is cheap because its mesh is small
> (nmesh 28 against LRG3's 64 — it is the smallest-VOLUME tracer despite having
> the most randoms), not because of threading. The corrected cost law is that
> the moment passes scale with the RANDOMS count (13.2/43.3 s/it against
> 11.5M/37.4M = 0.31, exact) while the kernels scale with the MESH, so the two
> must be estimated separately. Wall times: LRG3 6.3h, ELG2 ~13.3h, QSO ~18.5h
> — the last two exceed the 12h QOS cap and need a resume each. The original 12h
> requests were right and the advice to size them down was wrong.

BGS on Perlmutter with `OMP_NUM_THREADS=1`:

```
Computing moments of W12/W22   43 s/it     (unchanged -- FFT work)
Computing window kernels     16.68 s/it    (was ~550-750 s/row)
total                           2651 s     (44 min, 32 of it moments)
```

§107 inferred the oversubscription from timing and estimated ~3.3x. Measured, the
kernel loop is **~45x faster**; 128 forked workers each claiming 128 BLAS threads
on a 128-core node was thrashing far worse than the arithmetic suggested. The
moment passes are unaffected, which fits -- they are not in the forked pool.

Consequence: the 12h wall-time requests were ~16x too generous, and a full
six-tracer kernel set is about an hour, not a day. Size future requests from the
BGS number (moments dominate, and they scale with the randoms count).

### The MC noise floor: <=0.22% on the targets

LRG1 computed twice with identical settings -- locally and on NERSC -- so the
only difference is the 5000-kmode Monte Carlo draw:

```
diagonal ratio local/NERSC   median 1.00034   range 0.970-1.020   rms 0.76%
sigmas                       agree to 0.08% - 0.22%
```

0.76% per covariance element, damping to <=0.22% in the four sigmas. This is the
first quantification of run-to-run scatter in these labels; §110 measured
convergence in PADDING DEPTH but never at fixed settings.

**It is a per-tracer OFFSET, not per-sample scatter.** The kernels are
frame-fixed -- one set per tracer serves every cosmology -- so the emulator sees
a consistently shifted label rather than added noise across the training set.
That is much more benign than 0.22% next to a ~0.1% precision target would
otherwise suggest.

### BGS does not look like LRG1

The second complete tracer:

```
data cov      windowed/DESI  nn(win)  nn(DESI)   unwindowed/DESI
BGS                   0.706    0.442     0.514             2.536
LRG1                  0.936    0.531     0.550             3.965

targets/DESI        qiso    qap  f_sigmar      m
BGS  unwindowed    1.209  1.268     1.198  1.122
BGS  windowed      0.878  0.935     0.893  0.887
LRG1 windowed      1.056  1.085     1.033  1.090
```

Both improve substantially -- BGS +21% -> -12%, LRG1 +40% -> +6% -- but **BGS
lands BELOW DESI where LRG1 lands above.** The data-covariance values reproduce
§109's table (BGS 0.703, LRG1 0.931) to three digits, so this is the documented
per-tracer spread rather than something new, and §109 traced most of the ordering
to our P accuracy. But it means the windowed construction does not uniformly
reproduce DESI, and §111's "validated on LRG1" was a single favourable point.

A residual per-tracer spread of roughly ±12% survives into the labels. Whether
that is acceptable is a judgement about what the emulator is for, and it should
be made with all six in hand.

### The canonical LRG1 kernel is now the NERSC one

Once all six come from the same job array, having one tracer from a local run is
an inhomogeneity in the label set. So `kernels_LRG1_n1.0_kmin0.01.npz` is now
NERSC's, and the local run is kept as `..._localrun.npz` -- not a duplicate, but
half of the MC-noise measurement above, which cannot be reproduced without it.

**§110-§112 were measured on the local run.** On the canonical file LRG1 reads
0.01391 / 0.04574 / 0.04720 / 0.06470 against 0.01390 / 0.04564 / 0.04724 /
0.06464, and the ratios to DESI 1.057 / 1.087 / 1.032 / 1.091 against 1.056 /
1.085 / 1.033 / 1.090. Fourth-digit shifts, i.e. exactly the noise floor. No
conclusion moves; the digits do.


## §114 — we were comparing against the wrong DESI covariance, and that was most of the gap

§103's "uniform 20–35% over-tightness" has stood since it was written and shaped
every entry since, including this branch's framing. It is largely an artifact of
which DESI covariance the comparison used.

### The wrong object

`_cov_path(tracer, False, False)` returns
`covariance/covariance_spectrum-poles_{sample}.h5` — the bare mock covariance.
DESI do not fit that. Section 4 of 2411.12021:

> Eventually, to the galaxy power spectrum covariance, we add the systematic
> covariance matrices, namely: the marginalisation of the window matrix rotation
> parameter s [...]; the HOD+PWE systematic covariance matrix [...]; the imaging
> systematic covariance matrix

The covariance behind their published constraints is the one inside the fitted
bundle, `spectrum-poles-rotated_syst-hod_..._thetacut0.05` — which is where the
name has said so all along.

### What it costs

Our Fisher with each, against DESI's published sigmas:

```
tracer   cov source     qiso    qap    fsr      m
  BGS         plain    0.503  0.746  0.699  0.597
  BGS   syst bundle    0.719  1.039  1.000  0.771
 LRG1         plain    0.725  0.719  0.712  0.848
 LRG1   syst bundle    0.913  0.900  0.946  1.031
 LRG2         plain    0.623  0.584  0.663  0.724
 LRG2   syst bundle    0.805  0.733  0.881  0.926
 LRG3         plain    0.540  0.500  0.621  0.607
 LRG3   syst bundle    0.701  0.638  0.832  0.773
 ELG2         plain    0.724  0.640  0.634  0.955
 ELG2   syst bundle    0.969  0.880  0.917  1.161
  QSO         plain    0.784  0.839  0.682  0.960
  QSO   syst bundle    0.953  0.965  0.844  1.168
```

**Median 0.691 -> 0.907**, range 0.50–0.96 -> 0.64–1.17, and four entries now sit
ABOVE DESI. The forecast is no longer uniformly too tight; it is scattered about
0.9 with per-tracer structure.

Note the paper's own 0.46 sigma total systematic budget implies only ~10% in
quadrature — that is a PARAMETER-level figure. These matrices enter at the DATA
VECTOR level and are worth 1.15–1.45.

### The eliminations that led here, and what survives

Everything checked before finding this came back clean, which is what eventually
made "the comparison object is wrong" the only candidate left:

  - **covariance** — DESI's own matrix substituted (§109, and above)
  - **derivatives** — dP0/dqiso against the exact analytic
    `-(3 + dlnP/dlnk)·P`: median ratio **1.0002**, range 0.985–1.008
  - **multipoles** — DESI's fitted data vector is ells (0,2), 36 bins each, 72
    elements, on our grid. NOT (0,2,4), despite the 240x240 raw covariance files.
    Adding ell=4 makes us TIGHTER (qap -24% LRG2, -34% BGS), so it was never the
    fix, and it is not what they do either.
  - **k-range and binning** — identical; DESI's rows are selected onto our edges
  - **theta-cut** — DESI's theta-cut covariance is ~1% SMALLER, wrong sign
  - **systematic templates** — ~1% (§95)
  - **priors** — Table 4, verbatim, matches ours on every entry:
    `(1+b1)sigma8 U[0,3]`, `b2 sigma8^2 N[0,5^2]`, `bs sigma8^2 N[0,5^2]`,
    `alpha0/alpha2 N[0,12.5^2]`, `SN0 N[0,2^2]x1/nbar`, `SN2 N[0,5^2]x...`,
    and `alpha_iso/alpha_AP U[0.8,1.2]`, `f/f_fid U[0,2]`. Seven non-cosmological
    parameters, and our Fisher marginalises exactly those seven.
    (Our `dm` is U[-3,3] against their U[-0.8,0.8], but uniform priors contribute
    nothing to a Fisher, so it cannot matter here.)

### The nuisance priors are a 50% lever on sigma(m)

Widening only the Gaussian nuisance priors, LRG2:

```
                        qiso      qap  f_sigmar         m
prior x1 (baseline)  0.01494  0.04956   0.04936   0.06675
prior -> infinite    0.01570  0.05324   0.04953   0.10050
change                 +5.1%    +7.4%     +0.3%    +50.6%
```

m is a broadband tilt and so are b2, bs and the counterterms, so it is the most
nuisance-degenerate of the four. Since our priors match DESI's exactly this does
NOT explain any difference — but it does mean **sigma(m) is set as much by a
prior convention as by the data**, which is a property of the emulator's own
labels and worth knowing independently of DESI.

### A ShapeFit systematic layer, which does not currently exist

DESI ship `bao-recon_stat-only` AND `bao-recon_syst`, so `DESI_SYST_INFLATION`
is measured directly as their ratio (1.00–1.07, keyed on DH/DM/DV). **There is no
stat-only full-shape product** (§97), so the same construction is unavailable for
ShapeFit. It can be built from DESI's two covariances instead:

```
sigma(DESI syst cov) / sigma(DESI plain cov), our Fisher
          qiso    qap    fsr      m
BGS      1.429  1.393  1.431  1.291
LRG1     1.259  1.252  1.329  1.216
LRG2     1.292  1.255  1.329  1.279
LRG3     1.298  1.276  1.340  1.273
ELG2     1.338  1.375  1.446  1.216
QSO      1.216  1.150  1.238  1.217
```

~1.28 typical. Two DESI products differenced, nothing tuned to their answer, so
it stands on the same footing as the BAO layer under `feedback_no_fudge_factors`.

The size difference against BAO's 1.00–1.07 is the expected ordering rather than
a discrepancy: BAO measures a peak position and is robust to broadband
systematics, while full-shape reads the broadband itself, so imaging, HOD and
fibre-assignment hit it directly. An earlier draft of this entry called the two
numbers a collision; they are different parameters of different analyses.

### What is left

After the covariance fix the residual is ~10% median with real per-tracer
structure, not a uniform 30%. The remaining named mechanism is projection
effects, which DESI state explicitly for these parameters:

> we observe a systematic offset [...] caused by projection effects, mainly in
> alpha_AP and m, in those redshift bins with less constraining power

Our own Fisher->MCMC uplift is +13/+17/+11% and **-8% on m** — the wrong sign for
the parameter DESI names — and every chain we have runs at ~6–12 tau against
emcee's 50 tau criterion, which biases marginal widths LOW and worst for the most
correlated parameter. So the measurement that would test this is not yet in hand.

`comparison_plots.py --matrix-reference desicov_syst` plots against the fitted
covariance; `desicov` keeps the plain one, which remains the right object for
"what does the bare statistical covariance do" and the wrong one for "would we
agree with DESI".


## §115 — all six tracers on the corrected grid: the window is validated, and the residual is dense-vs-sparse

The last two kernel sets (ELG2, QSO) landed, so the 6x6 grid is finally complete
on the §110 kmin=0.01 grid. This is the first six-tracer measurement of the
windowed covariance, and the first that can be read at face value.

### Data covariance

```
tracer   ours/DESI   win/DESI   |corr| ours    win   DESI   nn ours    win   DESI
  BGS        2.536      0.706         0.039  0.027  0.072     0.054  0.442  0.514
 LRG1        3.965      0.937         0.034  0.030  0.073     0.047  0.530  0.550
 LRG2        3.610      0.873         0.027  0.031  0.070     0.037  0.535  0.548
 LRG3        2.980      1.022         0.017  0.024  0.062     0.021  0.462  0.480
 ELG2        1.139      0.688         0.007  0.019  0.042     0.004  0.362  0.379
  QSO        1.159      0.676         0.002  0.008  0.034     0.000  0.174  0.199
```

DESI's side is the PLAIN covariance throughout, which is the right reference here:
ours is Gaussian + window with no SSC (§112), so both sides are statistical-only
and the comparison is like-for-like. The systematics question (§114) only arises
when the reference is DESI's PUBLISHED sigmas.

**The nearest-neighbour column is the result.** Our unwindowed covariance has
essentially no adjacent-bin correlation — 0.000 for QSO, 0.004 for ELG2 — where
DESI's runs 0.199 to 0.550. Windowed, we reproduce it to **3–14% on every tracer**,
and the ORDERING across tracers as well. That is shape rather than scale, so no
normalisation error and no tuned factor could produce it. It is the strongest
evidence in §106–§115 that the construction is right.

### Target sigmas, against the same covariance

```
tracer     qiso     qap  f_sigmar       m
  BGS     0.878   0.935     0.893   0.887
 LRG1     1.057   1.087     1.032   1.091
 LRG2     1.006   1.118     1.015   1.041
 LRG3     1.074   1.132     1.046   1.128
 ELG2     0.815   0.850     0.842   0.913
  QSO     0.863   0.845     0.828   0.894
```

Every entry within **±18%**, and the diagonal deficit damps: a 29–32% shortfall in
the data covariance (BGS, ELG2, QSO) becomes 9–18% in the sigmas, roughly the
sqrt(C) expected with the nuisance marginalisation taking more out.

### The residual is dense-vs-sparse, and it is not new

```
LRG1, LRG2, LRG3   1.01 - 1.13    slightly ABOVE DESI
BGS, ELG2, QSO     0.82 - 0.94    BELOW
```

The same split §108 found in the window factor (monotonic in n̄P₀) and §109
attributed largely to our P accuracy. It survives onto the corrected grid
unchanged, so it is a real ±15% per-tracer structure rather than noise.

Also worth recording: ELG2 and QSO land at 0.688 / 0.676 on the data diagonal
against §109's 0.685 / 0.675 measured on the OLD (miscounted) kernels. The §110
first-bin fix barely moves a 36-bin median — exactly as it barely moved LRG2's —
while still being worth 12% on sigma(m). Those two facts are consistent and both
matter; a median is the wrong statistic for a one-bin defect.

### Status

The covariance side is complete. Six tracers, corrected grid, correlation
structure reproduced to 3–14%, target sigmas within ±18% of DESI's own
covariance pushed through the same Fisher. What remains for v4 is flipping
`windowed_cov` to default True and regenerating the labels.

The estimator check is NOT complete and is blocked on sampling rather than
compute — see §116.


## §116 — the MCMC walkers never started at the fiducial the data was built at

§115 left the estimator check blocked on sampling. It was blocked on a bug, and
every MCMC number recorded before this entry is invalid.

### The bug

`make_log_prob` built its starting point from each parameter's own default:

```python
fid = {str(p.name): float(p.value) for p in params}      # WRONG
```

but the data vector is built at `info["params"]`, which comes from
`theory_fiducial_params` (core.py:377). Those disagree on the bias: REPT's
default is `b1p = 1.0` while the data was generated at `b1p = 1.1822`
(= b1 x sigma8(z)). The walkers therefore started at a point that was not the
truth, and the log-probability says so:

```
log_prob at the walker start   -5921.8
log_prob at the true fiducial       0.0     (exactly, as it must be)
chi2 = 11844 on 72 data points, residuals reaching 40 sigma
```

The fix threads the data's own parameters through:

```python
def make_log_prob(likelihood, data_params=None):
    data_params = {str(k): float(v) for k, v in (data_params or {}).items()}
    fid = {str(p.name): float(data_params.get(str(p.name), p.value))
           for p in params}
```

and `sweep()` passes `info["params"]`.

### How it presented

As a slowly decaying acceptance rather than an obvious failure, which is why it
survived so long — the chains looked merely slow, not wrong:

```
             iter 10   iter 25   iter 50
broken         0.403     0.354     0.299    -> kept falling to 0.14
fixed          0.366     0.399     0.397    -> stable
```

Walkers 40 sigma from the peak spend the run migrating rather than sampling,
which decays acceptance and makes tau track chain length.

### --marg-linear

Added in the same entry. `alpha0p/alpha2p/sn0p/sn2p` enter P LINEARLY (see the
physical-basis translation at full_shape.py:1303), so desilike can solve them
analytically via `derived='.marg'`, cutting 11 sampled dimensions to 7. For
linear parameters this is EXACT — the marginal posterior on the compressed
parameters is identical either way — so it is a computational shortcut, not a
different statistical object, and it does not change what we compare to DESI.
`b1p/b2p/bsp` appear quadratically and stay sampled.

That the two configurations agree on qiso/qap/f_sigmar to ~5% is the empirical
check on this, and it is also the reason to keep a reduced `plain` set running
alongside the production `marg` one.

`bao/config_space.py:873` does the same thing by hand for BAO (`_chi2_marg`,
with `_predict` pinning every `al*`/`bl*` to zero), which is why the broadband
directions never entered the BAO sampled space and this class of problem never
surfaced there.


## §117 — the walker ball was genuinely wrong, and fixing it was NOT the fix

### What was wrong

`run_emcee` seeded walkers from hard-coded per-parameter widths defaulting to
0.1, against Fisher sigmas (which include the priors) of:

```
   param  init  Fisher   prior      init/Fisher
 alpha0p   0.1   6.644  N(0,12.5)        0.015
 alpha2p   0.1  12.095  N(0,12.5)        0.008
     bsp   0.1   3.029   N(0,5)          0.033
    qiso  0.01   0.011   uniform         0.93
```

emcee's stretch move proposes displacements along the line between two walkers,
so the ensemble IS the proposal distribution and can only move well along
directions it already spans. Starting ~125x too thin along `alpha2p`, the
ensemble spends the run inflating rather than sampling — and the timescale of
that inflation is the chain length, which is the tau ∝ n signature.

The fix draws `p0 ~ N(fid, C)` with C the Fisher covariance marginalised onto
exactly the sampled parameters, reusing the `_cov_keep_from_fisher_matrix` the
Fisher path already has. `_sf_fisher_reduction(info, return_full=True)` now also
returns `F_full` and `all_names`; the 4x4 reduction was useless for this because
it has already marginalised away the nuisance directions the sampler explores.

Verified on LRG2: `alpha0p` 0.015 -> 1.17 of the Fisher width, `alpha2p`
0.008 -> 1.68, everything else 0.87-1.42.

### It did not work

```
                n=150   n=300   n=450        n/tau
new plain        17.9    13.2    12.3
new marg         20.4    13.5    13.5
old plain        19.0    12.8    11.8        (at n=400/800/1200)
```

Same trajectory, pinned at ~12.5. Acceptance essentially unchanged (marg 0.423
at old n=400 against 0.411 at new n=450). **The ball was mis-shaped and fixing
it bought nothing measurable.** The fix is kept because it is correct, not
because it helped.

### The tau is real, not an estimator artifact

n/tau pinning at ~12.5 across plain/marg, two tracers and both ball shapes
looked suspiciously universal, so the autocorrelation function was computed
directly rather than trusting the summary number:

```
              lag1   lag5  lag10  lag20  lag40  lag80
plain LRG2   0.981  0.919  0.861  0.768  0.623  0.405
marg  QSO    0.968  0.861  0.752  0.598  0.376  0.135
```

Still 0.3-0.4 correlated at lag 80, so tau_true is ~100-200 and emcee's 33-41
at n=450 is itself biased low. Every parameter decays at nearly the same rate,
which is ONE slow global mode that everything projects onto — a single stiff
degeneracy, not eleven separate problems.

### A correction, recorded because the reasoning was wrong twice

The new ball was first read as "3.6-10x too WIDE on b2p/bsp" by comparing it
against widths measured from the OLD chains. Those chains were the ones just
condemned as under-converged, and `bsp` was the parameter with the largest
residual drift. That led to a hypothesis that `_sf_fisher_reduction` omits the
REPT priors and so over-marginalises, which would have made sigma(m) < Fisher a
Fisher-side artifact.

Both wrong. desilike's `Fisher.__call__` returns
`LikelihoodFisher.sum(self.likelihood_fishers + [self.prior_fisher])` with
`with_prior = True` (fisher.py:806) — priors are in. And the yardstick proves
itself broken: `alpha2p` has prior 12.5, Fisher 12.09, old chain 7.21, and no
posterior can be tighter than prior and likelihood combined. The chain column
was impossible, not the Fisher.

So the original attribution stands: sigma(m) coming in BELOW the Fisher is
under-exploration of the nuisance directions m is degenerate with. The
prediction that falsifies it is that sigma(m) should RISE toward the Fisher and
`alpha2p` widen from ~7 toward ~12 as the chains improve.


## §118 — DEMove is not the fix either

The one-slow-mode ACF signature points at a single stiff degeneracy, which is
the case emcee's `StretchMove` handles worst. It draws its scale from a FIXED
distribution (`a=2`, stretch.py:30) with no ndim dependence and pays for
dimension through the `(ndim-1)*log(z)` Jacobian in the acceptance ratio — so in
11 dimensions any z away from 1 is exponentially penalised and the surviving
moves are tiny. High acceptance with small steps is a slow random walk, which is
what 0.32 acceptance with ACF 0.4 at lag 80 looks like.

`DEMove` steps by the difference of two other walkers scaled by
`2.38/sqrt(2*ndim)` (de.py, "Pure MAGIC"), which DOES shrink with dimension, and
the difference vector inherits the ensemble's covariance so proposals align with
the degeneracy. Both moves are affine invariant, so this is orthogonal to §117.

Added `--moves {stretch,de}` (`build_moves()`), `de` being emcee's own
recommended `[(DEMove(), 0.8), (DESnookerMove(), 0.2)]`, and ran 4 chains paired
against the running stretch set — same seed, covariance, walkers, ball and cap.

```
                    n/tau            acceptance
                stretch    DE     stretch      DE
plain, n=300       13.2  13.9       0.284   0.074
marg,  n=150       20.4  21.4       0.410   0.213
```

Marginal on n/tau and much worse on acceptance — `gamma0 = 2.38/sqrt(22) = 0.51`
overshoots this posterior. **Neither move converges**, so the long correlation
time is a property of the posterior's geometry rather than of the proposal.

### What this means for the standard

The 50 tau criterion is not reachable here at any affordable length: with
tau ≈ n/12 the test `n > 50*tau` reads `n > 4.2n`. That is not a reason to
distrust the chains — it is a reason to judge them the way the BAO chains were
judged. `bao/mcmc.py:_run_emcee` has no convergence check at all; those numbers
rest on seed-sweep stability. The equivalent standard here is effective sample
size and the sigma-versus-n trace:

```
N_eff = nwalkers * n / tau  ->  32 * 3000 / 150 ~= 640   ->  sigma to ~2.8%
```

with the caveat that N_eff bounds NOISE, not BIAS — an under-explored chain
reports widths that are too small, which is what `bsp` at 0.07 of its Fisher
width and `dm` at 0.76 are showing.

### The walker count is not it either, and that falsifies the last mechanism

The ACF's one-slow-mode signature and the near-null eigenvalues suggested
rank-starvation: emcee splits the ensemble in half, so 32 walkers leave 16
points to define an 11-dimensional geometry, and affine invariance is a
property of the ALGORITHM — realising it needs an ensemble that can span the
shape. That predicted a large drop in tau for `plain` (11 dims, three near-null
correlation eigenvalues: 0.04, 0.01, 0.00 against a leading 3.10) and a small
one for `marg` (7 dims, conditioned at 17).

Run at 64 and 128 walkers against the running 32-walker chains as controls,
everything else identical, compared at matched n:

```
config  walkers    n=150     n=300     n=450       acceptance at matched n
plain      32     tau  8    tau 23    tau 37       0.359 / 0.322
plain      64                         tau 35       0.315
plain     128     tau  8                           0.357
marg       32     tau  7    tau 22    tau 33       0.410
marg       64               tau 21                 0.421
marg      128     tau  8                           0.427
```

**tau is within ~5% across 32 / 64 / 128 on both configs**, and acceptance does
not move. Neither prediction holds. Three hypotheses — the walker ball (§117),
the proposal (above), the ensemble size — and three negatives. The posterior is
also close to Gaussian in principal coordinates (skew <=0.2, excess kurtosis
<=0.47, curvature of each mode against PC1^2 <=0.10), so it is not a banana
either. **No mechanism is identified**; the long correlation time is a property
of this posterior and nothing tried so far shortens it.

One consequence changes how these are run. With `n/tau` pinned,

```
N_eff = nwalkers * (n/tau)  ~=  32 * 16.7  ~=  535    (marg)
```

is **independent of n** — running from 1650 to 3000 buys no precision. Only
more walkers or more seeds raise it, both at linear cost, and cost per
effective sample is `tau * cost_per_likelihood` regardless of walker count. An
earlier draft of this entry recorded rank-starvation as the explanation; the
measurement above is what retired it.

`marg` is the production configuration on the evidence: `n/tau` 13.5 -> 14.8 ->
16.7 at n = 300/750/1650 with acceptance flat at 0.409, against `plain` flat at
~12 with acceptance still sliding (0.235 at n = 2100).


## §119 — the theory-error covariance: built, measured, and negligible

### Why it was attempted

DESI add systematics to the DATA COVARIANCE rather than inflating parameter
errors (§114), so there is no stat-only full-shape product and our forecast has
no systematic layer. §114's construction — sigma(DESI syst cov)/sigma(DESI plain
cov) through our Fisher, ~1.28 — is not tuned to their answer and so satisfies
`feedback_no_fudge_factors`, but it is a FIXED per-tracer number measured at
DR1's cosmology and densities, and the emulator interpolates over a box that
varies both. It cannot transfer.

The derivable piece is the error from truncating the perturbation theory at one
loop, via Baldauf+16's theoretical-error formalism. `shapefit/theory_error.py`:

```
E_ell(k)            = A * |P_ell(k)| * [(k/k_NL) / (k_ref/k_NL_ref)]**p
C_th[(l,k),(l',k')] = E_l(k) * E_l'(k') * exp(-(k-k')^2 / (2 dk_corr^2))
```

### The false start, recorded because the failure mode is instructive

The first version used `(k/k_NL)**p` directly with `k_NL` from the displacement-
dispersion integral (0.2003 at z=0.295) and `p=4`. That puts `E/P = 99%` at
k=0.2 — a hundred times the model's measured accuracy — because those two
conventions do not pair. It showed immediately:

```
                    diag/DESI  mean|corr|     nn
windowed Gaussian       0.746       0.027  0.442
+ theory error          4.062       0.288  0.768
DESI (plain)            1.000       0.072  0.514
```

The RATIO form fixes it: the absolute k_NL convention cancels between numerator
and denominator, and only its cosmology dependence survives — which is the part
that was wanted.

### §112's concern does not apply

§112 found `C_SSC` moved the data covariance 38% and the targets 0.2%, because a
rank-one broadband term is absorbed by the marginalisation over `sn0p/alpha0p/
alpha2p`. Scaling `C_th` by hand on LRG2:

```
   scale   Cth/Cg     qiso     qap  f_sigmar      m
   1.000   2.4971    1.162   1.058    1.098   1.095
   0.100   0.2497    1.044   1.049    1.072   1.024
   0.010   0.0250    1.006   1.028    1.030   1.003
```

2-7% on the targets at `Cth/Cg = 0.25`, against SSC's 0.2% at a comparable
data-covariance change. The coherence length gives `C_th` band structure that is
NOT in the span of the smooth nuisance shapes, so it reaches the compressed
parameters. The construction is sound; only the amplitude was wrong.

### The amplitude

`A = 0.01`, from the N-body validation of the model we actually run: Chen, Vlah,
Castorina & White (2021, arXiv:2012.04636) report accuracy "at the percent level
for quasi-linear scales", and Chen, Vlah & White (2020, arXiv:2005.00523)
"sub-percent level on perturbative scales".

This is anchored at the POWER SPECTRUM level, so it never passes through our own
Fisher and carries no circularity. It is a property of velocileptors and would
be identical had DESI published different sigmas — which is the test
`feedback_no_fudge_factors` implies.

`k_NL_ref = 0.22261` at z=0.5 in the DESI fiducial, computed once.

### The measurement

```
 tracer      z    k_NL  E/P@kmax   Cth/Cg     qiso      qap  f_sigmar        m
    BGS  0.295  0.2003   0.01452  0.00112   1.0002   1.0038    1.0018   1.0001
   LRG1  0.510  0.2237   0.00933  0.00083   1.0002   1.0024    1.0016   1.0001
   LRG2  0.706  0.2464   0.00634  0.00059   1.0002   1.0014    1.0013   1.0001
   LRG3  0.918  0.2719   0.00427  0.00031   1.0001   1.0008    1.0008   1.0001
   ELG2  1.317  0.3216   0.00218  0.00005   1.0000   1.0001    1.0001   1.0000
    QSO  1.490  0.3437   0.00167  0.00001   1.0000   1.0000    1.0000   1.0000
```

**At most 0.38% (BGS, qap); median 0.01%.** Two orders of magnitude below
§115's ±15% per-tracer structure.

The redshift trend is the construction behaving as it should — 1.45% of P at
kmax for BGS (z=0.295, most nonlinear) down to 0.17% for QSO (z=1.49), with
`Cth/Cg` spanning a factor of ~100. Precisely the variation a fixed per-tracer
inflation cannot represent, and now known not to matter.

Robustness: reaching even 1.02 needs `Cth/Cg ~ 0.025`, i.e. 20-2000x larger,
i.e. `E/P ~ 5-10%` at kmax — flatly contradicting the published percent-level
accuracy. The conclusion survives any defensible `dk_corr` or `p`.

### What this says about DESI's systematic budget

If PT truncation is worth ~1.00 and DESI's systematic covariance is worth
1.15-1.45, then their budget is overwhelmingly **HOD + imaging + window
rotation** — exactly the three components that are NOT derivable without their
simulations. Their own model-validation papers agree: at kmax = 0.20 with a
single-box 8 (Gpc/h)^3 covariance, "much closer to what we expect for any
tracers/redshift bin by the end of five years of DESI observations", velocileptors
recovers within 1 sigma (Maus et al. 2024, arXiv:2404.07312); FOLPS and PyBird
report modelling errors "fully sub-dominant for the DESI statistical precision".

An earlier draft of this entry put the truncation systematic at ~2% by
transferring Maus's ~0.2 sigma parameter bias. That bias is the whole pipeline's
response to fitting AbacusSummit galaxies and folds in HOD-like effects; it is
not the truncation term and the two are not measuring the same thing.

### Decision

`theory_error=False` stays the default and production is unchanged. Including a
0.4% piece of the systematic budget while omitting the ~28% piece would produce
something that LOOKS like a systematic layer without being one; half a budget is
more misleading than none.

The forecast is statistical. PT truncation is quantified at <=0.4% and omitted.
The remainder is mock-calibrated and survey-specific, is applied only when
comparing against DESI's published sigmas, and never enters the emulator labels.

Two lasting uses for the module: the number itself, which is now citable rather
than hand-waved; and a kmax safety check, since the k at which `C_th` approaches
`C_gauss` is where the model runs out — independent confirmation that 0.20 h/Mpc
is safe rather than inherited.

Revisit if this is ever pushed well beyond DR1 precision — a full DR2 forecast,
or a design-box edge past 1.5x — since the ratio to a shrinking `C_gauss` is
what makes the term matter.

---

## §122 — frame-fixing was costing up to 67%, not 2.96%, and the fix is a shot-noise rescale

### What was believed

`windowed_cov.py` froze the thecov kernels at N=1.0 and used them at every
design point, on the grounds — recorded in its own module docstring and in §9.4
of the Notion pipeline page — that §107 had measured the approximation at 2.96%
at the box edge, and that interpolating kernels in N was worse (17.5%).

The second half is right. The first is wrong by an order of magnitude.

### What it actually costs

`core.py` hardcoded `n_factor=1.0` in the `windowed_gaussian_cov` call, so
thecov's randoms — and therefore its I integrals, and therefore its FKP shot
noise — sat at DR1 density at every point on the N axis. Measured against
kernels actually built at each density, worst corner of each tracer's box:

```
        frozen sigma error      Dw shape (FKP weight reshaping)
 QSO      -67%  /  +20%                0.014
 BGS      -21%  /   +9%                0.045
 LRG2     -26%  /   +7%                0.054
 LRG1     -25%  /   +7%                0.053
 ELG2     -41%  /  +18%                0.083
 LRG3     -31%  /  +11%                0.174
```

2.96% describes no tracer at any point in the box. Worse, at covariance level it
is not an amplitude error at all but a TILT across k — LRG2's diagonal runs from
-51% to -15% — because the cosmic-variance/shot-noise crossover moves with
density. The sigma compression hides that: it reports a single median.

It fails hardest exactly where the density axis matters most. A shot-noise
dominated covariance scales as (1/n̄)^2, so sparse tracers move most across the
box and suffer most from having n̄ frozen; QSO's covariance diagonal at its
sparse edge is off by a factor of nine.

### The false start

The obvious cheap fix — keep the frozen kernels, recompute the I integrals at
the design density — was tried first and returned a covariance 3.3x SMALLER than
truth, worse than doing nothing. That is not a physical result. `WinKernel` is
built from the W_ij catalogues in absolute units and `_build_covariance_survey`
divides by `I('22')**2`; the two are the same object at two normalisations, and
swapping one without the other is simply a wrong normalisation. The discrepancy
is predicted by `(I22(0.35)/I22(1.0))**2 = 2.1334` against a measured 2.1333.

Two incidental corrections from chasing it: `I()` caches into `self._cache` (via
`utils.cache_method`), NOT `self._I`, and `__getstate__` drops `_randoms` while
KEEPING `_cache` — except that no kernel file on disk carries a `_cache`, so the
integrals are always recomputed from whatever randoms are attached.

### The mechanism, and the fix

thecov builds each kernel term from a PAIR of W_ij catalogues (geometry.py
`C00exp`, line 1060): terms 0-8 are W22xW22, 9-13 are W22xW12, 14 is W12xW12 —
which are precisely cosmic variance, the mixed term, and shot noise, as their
consumers in covariance.py confirm. Each therefore carries a known power of the
density, and `I_ij` is the k=0 normalisation of the corresponding W field.

After the `I22**2` division the cosmic-variance block has NO density dependence
left — correct, cosmic variance does not care about n̄ — and the other two carry
one and two powers of `I12/I22`, which is the FKP shot noise. So the whole
correction is a scalar `r`, the shot-noise ratio between the design point and
the fiducial, applied as `(1, r, r^2)` to the three blocks. The textbook
`(P + 1/n̄)^2` structure falls out, which is what confirmed the block assignment
rather than a guess.

Randoms-derived, no free parameters, and `alpha` cancels. `_shotnoise_ratio`
compresses the randoms to a weighted histogram in NX once per tracer (error
2e-9 against the direct sum) so each design point costs microseconds instead of
a 10-37M-row reduction.

### Validation

All six tracers across their full boxes, against kernels built at each density.
Residual after the rescale, worst corner:

```
    QSO 1.4%   LRG2 4.4%   LRG3 11.5%   ELG2 13.7%    covariance diagonal
    QSO 0.7%   LRG2 3.0%   LRG3  8.2%   ELG2  7.8%    after Fisher compression
```

Quote the first row. The Fisher compression is about twice as forgiving as the
covariance, and reporting only sigma understates the residual by that factor.

The residual is the frozen window SHAPE, and it tracks the DISPERSION of w_FKP,
not its mean — the two steep-n(z) bins are worst, the near-uniformly-weighted
sparse ones near-exact. Mean swing was tried first as the predictor and does not
work (LRG3 has a SMALLER mean swing than LRG2 and twice the residual). The
dispersion metric ranks all six correctly but does not predict magnitude; use it
as a diagnostic, not a bound.

Supporting checks, because several of these numbers rest on kernels of differing
provenance:

- **Monte-Carlo floor.** The kernels are an average over up to 5000 randomly
  sampled k-modes with no seed, so two runs differ. Duplicate runs (LRG1 at
  N=1.0; LRG2 at N=0.35 on two grids) put the floor at 0.7% on the diagonal,
  0.2% in sigma, and +-8-13% in the worst generalised-eigenvalue direction. Every
  residual quoted above clears it. An earlier claim that the rescale left a
  "~15% worst direction" was retracted on this basis: that is the floor.
- **Grid.** Five of six tracers have multi-density kernels only on the old
  kmin=0.02 grid, whose first bin is the one §110 says thecov miscounts and
  which sits inside its fit range. Dropping that bin moves the residual by
  <=0.1% on ELG2, LRG3 and QSO; LRG2, which has both grids, agrees to 0.15%.
- **Lever arm.** Rescaling across a 4.3x density lever (LRG2 0.35 <-> 1.5, half
  again beyond anything production needs) costs 4.2%, versus 3.3% at 2.86x and
  0.9% at 1.5x. Sublinear, and signed: downward rescales under-predict, upward
  over-predict, in every target.
- **Reference validity.** "True" means kernels built at that density through the
  identical thecov path — the internally correct answer, not ground truth. It
  inherits our model of the N axis (uniform n(z) scaling with w_FKP recomputed,
  per `_load_randoms`). If that model is wrong, frozen and rescaled are both
  scored against the wrong target, but that is a question about the design axis,
  not about frame-fixing.

### What changed

- `bao/windowed_cov.py`: `_shotnoise_ratio`; `frame_fixed=True` on
  `windowed_gaussian_cov`, applying `(1, r, r^2)` to the frozen kernels;
  `_winkernel_fid` holds the pristine array so successive design points cannot
  compound each other's rescaling; module docstring rewritten.
- `shapefit/core.py`: passes the design point's
  `bao_core._nz_scale_factor(...)` instead of the hardcoded `n_factor=1.0`.
- `frame_fixed=False` loads kernels built AT the requested density and applies
  no rescale. That is the reference path every measurement here used, and it is
  why the option exists.

At N=1.0 the new path is bit-identical to the old, so DR1-density results —
including every sigma in §114 and §115 and the running MCMC chains, which use
covariance files built at DR1 density — are unchanged.

### Timing

`windowed_cov` still defaults to `False` and neither generator references it, so
NO training label has ever been produced through this path. The defect would
have entered the emulator at v4 and not before.

### Open

ELG2 and LRG3 sit at ~12-14% in their sparsest corner. Two NERSC kernel runs —
one per tracer, at the sparse end — would shorten those levers and bring both to
~2%; that is 2 runs, not the 10 a full per-tracer grid would need, and it is
independent of everything above. §9.4 on Notion still carries the 2.96% and
needs the same correction as the docstring.

---

## §123 — the systematic bundle is a factor of 3 in the covariance and 1% in the targets

### The question

`_FS_BUNDLES` resolves to
`likelihood_spectrum-poles-rotated_syst-hod_{sample}_thetacut0.05.h5`. A second
variant sits next to it on disk, `syst-rotation-hod-photo`, and every DESI
full-shape systematic likelihood is one or the other. Everything in §114 and
§122 -- the swap series, the 0.907, the 24 bundle MCMC chains -- used the first.
The obvious worry is that we picked the smaller systematic budget by accident.

Verified at the artifact rather than the code: `cov_LRG2_bundle.npz`, the file
the chains actually loaded, is bit-identical to `syst-hod`, at 1.4325x the
rotated stat-only covariance and 0.4622x `syst-rotation-hod-photo`.

### The measurement

Our Fisher under each covariance, against DESI's published sigmas:

```
  tracer                     variant     qiso      qap      fsr        m   diag/stat
     BGS     syst-hod  [_FS_BUNDLES]    0.719    1.039    1.000    0.771       1.770
     BGS     syst-rotation-hod-photo    0.731    1.045    1.018    0.776       2.417
    LRG1     syst-hod  [_FS_BUNDLES]    0.913    0.900    0.946    1.031       1.396
    LRG1     syst-rotation-hod-photo    0.913    0.901    0.947    1.031       1.581
    LRG2     syst-hod  [_FS_BUNDLES]    0.805    0.733    0.881    0.926       1.433
    LRG2     syst-rotation-hod-photo    0.817    0.740    0.886    0.927       3.186
    LRG3     syst-hod  [_FS_BUNDLES]    0.701    0.638    0.832    0.773       1.539
    LRG3     syst-rotation-hod-photo    0.702    0.645    0.839    0.776       4.224
    ELG2     syst-hod  [_FS_BUNDLES]    0.969    0.880    0.917    1.161       1.607
    ELG2     syst-rotation-hod-photo    0.974    0.896    0.962    1.275       2.292
     QSO     syst-hod  [_FS_BUNDLES]    0.953    0.965    0.844    1.168       1.611
     QSO     syst-rotation-hod-photo    0.955    0.972    0.847    1.178       3.183
```

**LRG3's covariance diagonal grows 4.22x and its sigmas move 0.1-0.9%.** Across
all six the largest change is ELG2's sigma(m) at 9.8%; everything else is <=2%.
So the choice does not compromise §114 or the chains, and `syst-hod` is arguably
the better object: it carries the systematic content that propagates without the
rank-2 inflation that does not, so it is far better conditioned for MCMC.

### Why, tested rather than asserted

The rank-2 explanation was checked where it could have failed -- if the
marginalisation is what absorbs the term, the effect must be LARGE before
marginalising and small after. LRG3, ratio (rot-hod-photo / syst-hod):

```
   marginalised    1.0012   1.0106   1.0082   1.0047
   fixed nuisance  2.0588   1.2498   2.0422   4.6386
```

With the seven REPT nuisances held fixed the extra systematic DOUBLES
sigma(qiso) and sigma(f_sigmar) and inflates sigma(m) by 4.6x. Marginalised, it
is gone. This is absorption, not insensitivity, and it is independent support
for §112's SSC result, which rested on the same argument at a much smaller
amplitude.

### What the systematics actually are

The bundle carries a 72x1050 window matrix whose theory side decomposes exactly:

```
  theory/spectrum   3 x 349  (P0, P2, P4 on a fine k grid)   = 1047
  theory/rotation   2 values                                 = 2
  theory/photo      1 value                                  = 1
                                                        total 1050
```

So rotation and photo are not a measured covariance at all -- they are THREE
extra nuisance amplitudes appended to the theory vector, with templates in the
last three columns of the window. Their "systematic covariance" is the
marginalisation `W_t Sigma_prior W_t^T` over those amplitudes, which is why
differencing gives a matrix that is rank 2 to 99%. HOD is the different one:
rank ~22, mock-calibrated from HOD variations, and the piece that reaches the
targets.

The systematic covariances are recoverable by differencing matched files
(`(+syst) - stat`), and every difference is positive semi-definite, which is the
check that the files correspond. They are NOT usable in production: they live in
the rotated + thetacut basis (no unrotated full-shape syst product exists, only
BAO), and they are DR1-specific -- fixed at one cosmology, density and footprint,
so they cannot transport across the design box. Validation only.

### The caveat that matters

"Absorbed by our marginalisation" is not "unimportant". What the test shows is
that our seven-parameter broadband nuisance basis already spans the directions
DESI's rotation and photo templates occupy -- a fact about our model's
flexibility as much as about their systematics. The marginalised errors are an
order of magnitude larger than the fixed ones throughout (LRG3 sigma(m): 0.0025
fixed, 0.046 marginalised), so the nuisances dominate the budget and a
systematic has to be strongly non-degenerate with them to register at all. Under
a stiffer nuisance model these terms would be worth a factor of 2 to 4.

---

## §124 — the six rho are NOT validated, and the covariance is not what is wrong

### Why this was looked at

The emulator emits ten targets: four sigmas and six correlations. Every
validation to date -- §94, §108, §114, §115, §122, §123 -- measured sigmas. The
rho had no external check at all. §123 closed the covariance question at sigma
level; this closes the rho question, and the answer is worse.

Two agents, one over the FISHER forecast under three covariances, one over the
completed MCMC chains. Both against `desi_reference.sigma_targets`, whose rho
come from the transcribed Appendix A 4x4 (arXiv:2411.12021, ShapeFit-alone) as
`C[i,j]/(sig_i sig_j)`, in the same basis order as `core.TARGET_NAMES`.

Differences are reported as ABSOLUTE `rho_ours - rho_DESI`. A ratio is
meaningless for a quantity that can sit near zero or take either sign, which is
also why the rho plot has no residual row.

### Fisher, three covariances

```
covariance                     mean|d|   max|d|   n>0.1   sign flips
1. UNWINDOWED Gaussian-only     0.1480   0.3870    23/36        6/36
2. THECOV WINDOWED              0.1483   0.3856    24/36        6/36
3. DESI SYST-HOD BUNDLE         0.1845   0.4626    29/36        9/36
4. DESI STAT-ONLY (rotated)     0.1856   0.4614    29/36        8/36
```

**Our own covariances agree BEST**, by a real margin, and the two of them are
interchangeable for rho (0.014 apart). Feeding DESI's own measured covariance
into our Fisher makes the correlations agree WORSE. Whatever is wrong is not the
covariance.

In like-for-like terms the rho are ~4x worse than the sigmas: mean |drho| 0.148
against a mean |rho_DESI| of 0.258 is ~57% relative, where the sigmas land at
14-20%.

### Which pairs, and what moves them

Covariance-swap diagnostic (our windowed vs DESI stat-only, identical Fisher,
only C changes) moves rho along only TWO pairs:

```
  qiso-qap   +0.23 .. +0.32
  qiso-fsr   -0.13 .. -0.26
  the other four            < 0.08
```

So roughly half the discrepancy is covariance and confined to two pairs. The
rest cannot be fixed by any covariance.

### rho_f_sigmar_m is the failure

```
              DESI        our Fisher      our MCMC
LRG1..QSO   +0.23..+0.37   0.00..+0.08   -0.08..-0.28
```

A SIGN disagreement on five of six tracers, under every covariance and both
estimators, and MCMC moves AWAY from DESI rather than toward it. This one pair
contributes ~0.40 of the ~0.15 mean, 2.7x the next worst.

### Fisher fails systematically on rho, coherently

MCMC - Fisher, signed, same sign in all 12 tracer-runs:

```
  rho_qap_f_sigmar   +0.113 / +0.126
  rho_f_sigmar_m     -0.203 / -0.199
  rho_qap_m          -0.095 / -0.119
```

The non-Gaussianity is concentrated in pairs involving **m** -- the same
parameter whose sigma ratio went BELOW 1 while the others went above (§122
report). `rho_qiso_qap` and `rho_qiso_f_sigmar` are reproduced within the seed
scatter. Seed rms on rho is 0.010-0.065 (mean 0.030), and 30 of 36 rho differ
from DESI by more than one rms, so these are signal.

### Our rho are too FLAT across tracers

```
            DESI spread (std)      ours (std)
  qiso-m    -0.36..-0.22 (.056)   -0.21..-0.16 (.015)
  qap-m     -0.25..-0.13 (.040)   -0.08..-0.02 (.019)
  fsr-m     -0.01..+0.37 (.124)   -0.01..+0.08 (.033)
```

Three to four times too little tracer-to-tracer variation, in every m-involving
pair. The shape parameter's degeneracy structure is the weak link.

### A tension the emulator has to carry

The windowed covariance agrees better on rho (0.146 vs 0.187 for the bundle,
better on 5 of 6 tracers); the bundle agrees far better on sigma (mean
|ratio-1| 0.110 vs 0.317). **The covariance that best reproduces DESI's error
SIZES is not the one that best reproduces its error SHAPE**, and one ten-output
vector has to carry both.

### The live lead, flagged as hypothesis

The `mcmc_plain` chains -- same covariance, four linear nuisances SAMPLED rather
than analytically marginalised -- give `rho_f_sigmar_m` = +0.21, +0.13, +0.08,
+0.07, +0.01, -0.21 (BGS..QSO), positive for five of six and much closer to
DESI's sign. That points at the analytic broadband marginalisation rather than
the covariance. NOT established: those are single-seed, poorly mixed (tau ~250-
275 vs 118-212 for marg, acceptance 0.21 vs 0.40), and this tree has a recorded
history of BB-sampling injecting noise (`feedback_mcmc_chain_noise_sparse_tracers`).
Needs a multi-seed plain run.

### Caveats

- **No chain reports `converged: True`.** All 48 marg chains hit the 3000-iter
  cap at 14-26 autocorrelation times. The seed rms is a 4-sample estimate and
  would not reveal a bias common to all four seeds.
- **BGS `rho_qiso_qap` is the largest single cell (+0.387) and is partly on
  DESI's side**: `check_compressed` records that DESI warn their BGS alpha_AP is
  prior-dominated (flat 0.8-1.2), so that correlation is partly a prior artefact
  rather than a measurement.
- Whether other DESI posteriors are prior-truncated was not checked. If they
  are, some of the fsr-m gap could also be on their side.

### What changed in code

`plot_rho` gains the same `--cov-series` encoding as the forecast plot: colour
is the covariance, shape is the estimator, MCMC carries seed-rms bars. No
residual row, for the reason above.

Also fixes a label bug: `name[4:].replace("_", ", ")` reads the underscore
INSIDE `f_sigmar` as a separator, so the panels read "qiso, f, sigmar" -- three
names for a two-parameter correlation. `_rho_label` splits on the parameter list
instead and renders proper maths.

---

## §125 — The paper's §5/§5.7 were reachable all along, and they name our two failing parameters

§19 aligned the pipeline against §4.7 and Table 4 by hand and that alignment
stands. What did not happen was reading the rest of the paper: arXiv's HTML and
ar5iv both truncate 2411.12021 before §4.6, and I recorded that as "the source
is unreachable" rather than trying the PDF. `curl` plus `pdftotext -layout`
returns the whole thing. The gap was mine, not the source's.

Three things were sitting in the unread part.

### The projection-effects attribution is real and sourced

Opening of §5, p. 28, verbatim:

> we observe a systematic offset on the derived cosmology parameters caused by
> projection effects, **mainly in alpha_AP and m**, in those redshift bins with
> less constraining power. This systematic offset is the main reason for our
> choice of not using ShapeFit parameters for cosmological inference.

§124 eliminated covariance, bundle, configuration, theory, priors,
marginalisation and transcription as causes of the rho failure and left "the
compression itself and projection effects" as the remainder. DESI name the same
two parameters: `m`, which carries our sign-wrong `rho(f_sigmar,m)` on five of
six tracers, and `alpha_AP`/`qap`, which is in the only other covariance-sensitive
pair. Suspect and symptom now coincide. This is not proof of mechanism — it is
the first external evidence that the remainder in §124 is the right remainder,
and it is an effect a Fisher structurally cannot produce.

An earlier revision of the Pipeline page marked this attribution "could not be
located in the paper and should not be relied on". Corrected.

### DESI's published covariance is not the raw mock estimate

Per §5.7 and §5.8 it is 1000 EZmocks, times a per-tracer multiplicative factor,
times Hartlap, times Percival, before the systematic matrices are added:

```
    Table 3:  BGS 1.39   LRG1 1.15   LRG2 1.15   LRG3 1.22   ELG2 1.29   QSO 1.11
```

These are calibrated by tuning RascalC **to reproduce the DR1 data** (§5.7),
which makes them data-derived scalars — precisely the object the no-fudge-factors
policy forbids, and correctly so: they correct a deficiency of EZmocks that an
analytic covariance does not have. Hartlap x Percival at N_obs=1000, N_bins=72,
N_params=7 (their N_params is the same seven nuisances we Schur-marginalise) is
1.1472 in variance, 1.0711 in sigma; DESI note it is smaller than the Table 3
rescale, and it is.

**It does not explain §15.2's dense-vs-sparse split.** Spearman rank correlation
between Table 3 and our win/DESI covariance ratio is **+0.086**; against the mean
sigma ratio, **-0.143**. Both are consistent with zero, and the ordering is wrong
in the obvious places — LRG3 carries the second-largest DESI inflation and our
highest ratio, QSO the smallest inflation and our lowest. Add the calibration
factor to the eliminated list, not the explanation.

§5.7 also states a size for the comparison we are running: with realistic
`altmtl` fibre assignment there is a **~20% mismatch between EZmocks and analytic
covariance in Fourier space**, while configuration space agrees within statistical
scatter. Our windowed covariance is a Fourier analytic Gaussian, so a residual of
that order against a mock-based reference is documented behaviour of the
comparison, not necessarily a defect in ours.

### Table 7, for the systematic budget

Total 0.46 sigma of the DR1 error, from contributions at or above 0.2 sigma:
HOD ~0.3, PWE ~0.2, fibre assignment ~0.2, imaging ~0.2 (ELG/QSO only).
Theory is "not detected for DR1" (<0.1) across four EFT models at kmax=0.20 —
which is the paper's own statement that §19's theory-code elimination was the
right call.

### What changed

- `shapefit/CHANGELOG.md`: this entry.
- Pipeline Notion page: §10's "unlocatable" note corrected and sourced; §15.1
  gained what DESI's denominator actually contains and the Spearman elimination;
  §15.5 gained the alpha_AP/m coincidence; the source table gained §5, §5.7,
  Table 3, §5.8 and Table 7.
- No code changed. Nothing here moves a number in the pipeline; it moves what
  the residuals can be attributed to.

**Fetch the paper with `curl -sL https://arxiv.org/pdf/2411.12021 -o x.pdf &&
pdftotext -layout x.pdf` before claiming a section is unreachable.**

---

## §126 — The rho comparison is in the wrong basis: Appendix A carries an m-correction our target does not

Prompted by "don't we have the exact ShapeFit values from Appendix A?". We do,
and reading them next to the code shows §124 compared two different quantities.

### The two conventions

DESI's Eq. (4.10) defines the ShapeFit amplitude at 8 h^-1 Mpc:

```
    sigma_s8 = sigma_s8_fid * A^(1/2) * exp[ (m/2a) * tanh( a * ln(rd_fid/s8) ) ]
```

with a = 0.6, s8 = 8 h^-1 Mpc, rd_fid = 99.08 h^-1 Mpc, giving

```
    d ln(f_sigma_s8) / dm = tanh(0.6 * ln(99.08/8)) / 1.2 = 0.75577
```

Table 9's caption states it outright: *"The reported f sigma_s8/(f sigma_s8)_fid
parameter does include the m-correction factor of Eq. (4.10)."* Appendix A is in
that basis.

Our target is not. `ShapeFitPowerSpectrumTemplate` varies `(qiso, qap, df, dm)`
with `df` a free multiplier on `f`, and `_sf_fisher_reduction` applies
`J = diag(1, 1, f_sigmar_fid, 1)`. So our `f_sigmar` is `df * f_sigmar_fid` — an
amplitude with **no m-dependence**. The ShapeFit tilt of Eq. (4.9) vanishes at
the pivot by construction, so the `Ap`-convention amplitude is m-independent
exactly; the `sigma_s8`-convention one is not.

`desi_reference.py` then maps `f_sigma_s8 -> f_sigmar` and `m_plus_n -> m` with
**diagonal normalisation only** (each side divided by its own fiducial, then
`C[i,j]/(sig[i]*sig[j])`). No Jacobian anywhere. The rho we have been scoring
compares our `(df, dm)` correlations against DESI's `(f sigma_s8, m+n)`
correlations.

### It is material

Applying the linearised shear `J[2,3] = 0.75577 * f_sigmar_fid` to our own 4x4
(REPT, windowed, DR1 counts):

```
    tracer   rho(f,m) ours   + shear   DESI      sig(f) ours   + shear   DESI
      BGS          0.0209     0.4880   -0.0144        0.0587    0.0673   0.0941
     LRG1          0.0706     0.4902    0.3428        0.0472    0.0540   0.0643
     LRG2          0.0842     0.5107    0.2423        0.0357    0.0414   0.0530
     LRG3          0.0740     0.4561    0.2315        0.0308    0.0345   0.0473
```

The term is worth **~0.4 in rho** — three times the mean |drho| of 0.148 that
§124 called a failure. It also moves sigma(f_sigmar) toward DESI on all four
tracers (LRG2 0.673 -> 0.780 of DESI).

### What this does and does not settle

It does **not** close §124. The linearised shear OVERSHOOTS on LRG1/2/3
(0.46-0.51 against DESI's 0.23-0.34) and is badly wrong for BGS (0.49 against
-0.01). Backing DESI's LRG2 out of their basis into ours gives an implied
rho(df,dm) of about -0.21 where we have +0.08, so a real disagreement survives
the transformation — it is simply a different disagreement from the one recorded.

What it does settle is that **§124's numbers were not measured like-for-like**,
and the conclusion drawn from them — that covariance, theory, priors and
marginalisation are all eliminated so projection effects must be the remainder —
rests on a comparison that has a basis error in it. §124's elimination chain is
not thereby wrong, but it is not established either. Redo it in a single basis
before citing it.

Also unresolved: which convention the **emulator's target** should be in.
`bedcosmo` consumes `f_sigmar`. If it interprets that as DESI's f sigma_s8, the
labels are physically mis-specified, not merely mis-compared, and every covar
dataset carries it.

### Flag on desilike (upstream, does not affect the forward model)

`power_template.py:683` computes the exponent as
`tanh(self.a * self.fiducial.rs_drag / self.r)` — **no logarithm**, against
Eq. (4.10)'s `tanh(a * ln(rd_fid/s8))`. The argument is then 7.43 rather than
1.51 and the tanh saturates to 1.000, giving `exp(dm/2a)` = `exp(0.8333 dm)`
against DESI's `exp(0.75577 dm)`, a 10% difference in the coefficient. This
only touches the EXTRACTOR path (`dfextractor='fsigmar'`, cosmology -> df), not
the forward template, so no production number moves — but the mean pipeline
uses that path. Verify against Brieden+ 2212.04522 Eq. 3.11 before acting.

Note also that setting `dfextractor='fsigmar'` changes **nothing** in a forward
evaluation, which is worth recording so it is not tried again as a fix: the
extractor derives `df` from a cosmology, while the template varies `df` as a
free parameter regardless. Tested both ways on LRG2, all four sigma and all six
rho identical to every printed digit.

### What changed

- `shapefit/CHANGELOG.md`: this entry. No code changed yet.
- Supersedes §73's "there is no missing off-diagonal term, §64's concern is
  withdrawn". §73 was reading DESI's LIKELIHOOD, whose internal observable is
  `f_sqrt_Ap`, and was right about that. It did not check Appendix A, which is
  the object we actually score against and which is in the other convention.

### §126a — measured in all three pairings, and the correction to §126 above

Six tracers, REPT, windowed, all six rho, mean |drho| against DESI:

```
    comparison                                    mean|drho|    max   signs
    MIXED (production, what S124 scored)              0.1483  0.386   30/36
    both Ap    (rotate DESI down into ours)           0.1596  0.565   29/36
    both s8    (shear ours up into DESI's)            0.1385  0.502   31/36

    pair                mixed   both Ap   both s8
    qiso,qap           0.1319    0.1319    0.1319     <- basis-invariant
    qiso,f_sigmar      0.1840    0.1216    0.1080
    qiso,m             0.1289    0.1289    0.1289     <- basis-invariant
    qap,f_sigmar       0.1079    0.1912    0.0569
    qap,m              0.1331    0.1331    0.1331     <- basis-invariant
    f_sigmar,m         0.2038    0.2510    0.2724
```

**The basis error is real but it is NOT the cause of the rho failure, and §126's
"§124 is not established" was too strong.** Correcting the basis moves the score
by less than 7% in either direction. Three of the six pairs do not touch
`f_sigmar` at all and are invariant under every rotation considered; they sit at
0.129-0.133 on their own. §124's finding stands, and `rho(f_sigmar,m)` gets
WORSE in the self-consistent basis, not better (0.2038 -> 0.2724).

So the basis error was partially CANCELLING the disagreement rather than causing
it. Both facts are worth keeping: the comparison was wrong, and fixing it does
not rescue the rho.

### The internal inconsistency is the part that actually needs fixing

Our own two label sets are in different conventions:

- `fourier_space.py:289`, MEAN worker: `float(extractor.f_sigmar)` — desilike's
  extractor, which DOES carry `exp(dm/2a * tanh(...))`. sigma_s8 convention.
- `fourier_space.py:135`, COVAR reduction: `J = diag(1, 1, f_sigmar_fid, 1)` on
  `Cov(qiso, qap, df, dm)` — m-independent. Ap convention.

bedcosmo consumes both. The mean side already agrees with DESI's published
convention, so the consistent end state is **both in sigma_s8**: add
`J[2,3] = c * f_sigmar_fid` to `_sf_fisher_reduction` and set `ap_basis=False`.
That is also the pairing that scores best above. Not applied here — it changes
every covar label and invalidates the existing training data, so it is a
regeneration decision, not a drive-by edit.

One open sub-question before doing it: **which c**. DESI's Eq. (4.10) gives
0.75577; desilike's extractor — the thing our MEAN labels already use — gives
0.83333 because of the missing logarithm flagged in §126. They differ by 10%,
and the mean labels are currently built on the larger one.

### What changed

- `shapefit/desi_reference.py`: `to_ap_basis()` plus `_SF_A/_SF_S8/_SF_RD_FID/
  _SF_DM_COEFF`, and `sigma_targets(..., ap_basis=True)` applying it. This makes
  the comparison correct *for the current production target convention*. When
  the covar target moves to sigma_s8, flip this default to False.
- `comparison_plots.py`, `compare_to_desi.py` and `mcmc.py` pick it up through
  `sigma_targets` with no change. `datavector()` is untouched and still returns
  the verbatim published transcription.

### §126b — reconciled: the "5/6 sign-wrong" is the MCMC, and the basis fix RESOLVES it

§126a scored the basis correction on the FISHER only and concluded "the basis
error is not the cause". That conclusion does not survive doing the same thing
to the chains.

### Where the 5/6 came from

§124's own table already separates the estimators:

```
              DESI        our Fisher      our MCMC
LRG1..QSO   +0.23..+0.37   0.00..+0.08   -0.08..-0.28
```

The Fisher row is non-negative and matches DESI's sign — it is 3-5x too FLAT,
not flipped. Only the MCMC row is flipped. §124's prose, "a SIGN disagreement on
five of six tracers, under every covariance and both estimators", overstates its
own numbers: the "both estimators" clause is wrong, and "five of six" is the
five non-BGS tracers of the MCMC row. Today's Fisher measurement reproduces
§124's Fisher row exactly (mean |drho| 0.1483, 6/36 flips) — the two are
consistent, they are simply about different estimators.

### Applying the shear to the completed chains

`run_s117`, 4 seeds per tracer, rebuilt 4x4 from the stored sigma+rho, sheared
with `J[2,3] = 0.75577 * f_sigmar_fid`:

```
   tracer   Fisher  F+shear     MCMC  M+shear     DESI
      BGS    0.010    0.477   -0.167    0.272   -0.014
     LRG1    0.063    0.484   -0.086    0.295    0.343
     LRG2    0.079    0.508   -0.109    0.278    0.242
     LRG3    0.070    0.454   -0.110    0.238    0.232
     ELG2    0.005    0.656   -0.277    0.232    0.369
      QSO   -0.009    0.444   -0.252    0.155    0.235
```

Every MCMC value flips to DESI's sign, and LRG1/LRG2/LRG3/QSO land within
0.02-0.08 of it. The Fisher overshoots to ~0.45-0.66 because it started too
flat — which is a statement about the Fisher, not about the basis.

Per pair, MCMC against DESI:

```
    pair              prod     s8    |d| prod   |d| s8
    qiso,qap         0.124  0.124      0.1421   0.1421   invariant
    qiso,f_sigmar    0.159  0.064      0.1491   0.1178
    qiso,m          -0.233 -0.233      0.0695   0.0695   invariant
    qap,f_sigmar    -0.571 -0.613      0.0453   0.0506
    qap,m           -0.125 -0.125      0.0722   0.0722   invariant
    f_sigmar,m      -0.167  0.245      0.4012   0.0988

    mean |drho|   production 0.1466   both-s8 0.0918   (-37%)
    sign agreement     27/36 -> 31/36
    relative to mean |rho_DESI| = 0.2583:   57% -> 36%
```

`rho_f_sigmar_m` was §124's headline failure — "contributes ~0.40 of the ~0.15
mean, 2.7x the next worst". It drops by 75%, from 0.4012 to 0.0988.

### Standing correction

§124's rho failure is **substantially a basis artifact after all**, for the
estimator that matters. §126a's "the basis error is NOT the cause" was measured
on the Fisher and should not have been generalised; the same mistake §124 made
in the other direction. Corrected here, not silently.

What survives: `rho_qiso_qap` at 0.142 is basis-invariant and is now the worst
pair, and the residual 36% relative is still not the sigma-level agreement. But
"the six rho are validated and FAILING" is too strong — with the correct basis
and the marginal-posterior estimator they sit at 0.09, and the one catastrophic
pair is explained.

This raises the priority of the covar-target convention change in §126a from a
consistency tidy-up to a correctness fix that materially improves the labels.

### §126c — the coefficient question, quantified (and it is smaller than §126a implied)

`f_sigma_s8 ∝ exp(c*m)`. Two values are in play:

```
    source                            tanh argument              c
    DESI Eq. (4.10)   tanh(a*ln(rd/s8))/(2a)   1.5099 -> 0.90692    0.75577
    desilike :683     tanh(a*rd/s8)/(2a)       7.4313 -> 0.99999    0.83333
```

desilike is missing the `np.log`. The diagnostic is that its tanh argument is
7.43, so the tanh returns 0.9999993 and contributes nothing — a tanh that always
saturates is not deliberate. With the log it returns 0.907 and is doing work.
`rs_drag` from cosmoprimo is ALREADY in h^-1 Mpc (99.0844); do not multiply by h
again, which is a trap I fell into once here.

Where it bites, measured rather than asserted:

- **rho: negligible.** Reshearing the run_s117 chains with 0.83333 instead of
  0.75577 gives mean |drho| 0.0916 vs 0.0918 over all pairs, and 0.0962 vs
  0.0988 on `rho_f_sigmar_m`. Both land on DESI. This does NOT need settling
  before the covar-target change, contrary to §126a's framing.
- **mean-pipeline VALUES: matters at the box edge.** `exp(0.07756*m)` is +0.23%
  at m = 0.03, +0.78% at 0.1, +2.35% at 0.3, +6.40% at 0.8. DR1's measured
  |m+n| <= 0.065, so sub-0.5% against DESI — but the design box runs much wider,
  and every mean label carries it.
- **internal consistency: matters by definition.** MEAN labels are built on
  0.83333 today. Whatever the covar target is sheared with must match, or the
  two halves disagree again in a new way.

Recommendation: shear the covar target with **0.75577** and fix the extractor
locally to use the log, so mean and covar both sit on DESI's definition. The rho
result is insensitive to the choice, so this is about the mean labels and about
not shipping a known upstream bug, not about the §124 residual.

---

## §126d — both label sets moved to DESI's sigma_s8 convention

Implements the change §126a-c argued for. Three edits, no new machinery.

1. **`fourier_space._sf_fisher_reduction`** — the Jacobian is sheared, not
   diagonal:

   ```python
   J = np.diag([1.0, 1.0, f_sigmar_fid, 1.0])
   J[2, 3] = desi_reference._SF_DM_COEFF * f_sigmar_fid      # 0.75577 * f_fid
   ```

   The covar target is now `f_sigmar_fid * df * exp(0.75577 * dm)`, which is
   DESI's Eq. (4.10) quantity.

2. **`fourier_space._worker_run_mean_targets`** — the MEAN target goes through
   `desi_reference.fix_desilike_fsigmar`, which divides out desilike's 0.83333
   and multiplies back DESI's 0.75577. A no-op at `dm = 0`, so every fiducial
   null test is untouched.

3. **`desi_reference.sigma_targets`** — `ap_basis` default flips `True -> False`.
   Both sides are now in the same convention, so DESI's published matrix is used
   as printed. The `True` path is kept for scoring datasets whose covar labels
   predate this.

### Verification

Six tracers, REPT, windowed, Fisher, against `sigma_targets` with the new
default — reproduces §126a's independently-computed "both s8" row exactly:

```
    mean |drho| 0.1385   max 0.5024   signs 31/36
    S126a predicted     0.1385         0.5024        31/36
```

and sigma(f_sigmar) matches the hand-sheared values of §126:

```
    tracer     BGS     LRG1     LRG2     LRG3     ELG2      QSO
    sigma  0.06728  0.05402  0.04137  0.03446  0.02650  0.02799
```

### Where this leaves the six rho

Fisher 0.1385, chains 0.0918 (§126b) against a mean |rho_DESI| of 0.2583. The
`rho_f_sigmar_m` catastrophe is gone. `rho_qiso_qap` at 0.142 is basis-invariant
and is now the worst pair — that one is untouched by any of this and is the
right next target.

The Fisher still overshoots `rho_f_sigmar_m` (0.44-0.66 against DESI's
0.23-0.37) because it was too flat before the shear and the shear is applied to
a curvature rather than a posterior. Judge rho on the chains, not the Fisher:
DESI publish a Gaussian fit to a MARGINAL posterior, which is what the MCMC
estimates and what a Fisher structurally cannot.

### 🔴 Every existing shapefit dataset is now stale

Both label sets changed:

- **covar**: `sigma_f_sigmar` and the three rho involving `f_sigmar` all move.
  `sigma_qiso`, `sigma_qap`, `sigma_m`, and `rho_qiso_qap` / `rho_qiso_m` /
  `rho_qap_m` are unchanged (the shear does not touch them).
- **mean**: `f_sigmar` moves by `exp(-0.07756 * dm)` — 0 at the fiducial, +0.78%
  at `dm = 0.1`, +6.40% at `dm = 0.8`.

Regenerate before training anything on them, and do not mix pre- and post-§126d
versions in one dataset. bedcosmo consumes both label sets and they are now in
ONE convention for the first time.

---

## §127 — rho(qiso,qap) and rho(qiso,f_sigmar) are ONE degree of freedom: the l0xl2 cross-block

§124 noticed the covariance swap moves only these two pairs. This identifies the
structure and explains why DESI's OWN covariance scores worse than ours.

### They are the same finding

Zeroing the l0 x l2 cross block of the data covariance, REPT, DR1 counts:

```
  tracer  variant                  rho(qiso,qap)   rho(qiso,fsr)
    BGS   windowed                        0.249          -0.031
    BGS   windowed, no l0xl2             -0.078           0.180
    BGS   DESI bundle                     0.001           0.142
    BGS   DESI bundle, no l0xl2          -0.049           0.161
    BGS   DESI published                 -0.137           0.321
   LRG1   windowed                        0.243          -0.013
   LRG1   windowed, no l0xl2             -0.046           0.165
   LRG1   DESI bundle                    -0.088           0.215
   LRG1   DESI published                  0.211          -0.031
   LRG2   windowed                        0.218           0.014
   LRG2   windowed, no l0xl2             -0.055           0.174
   LRG2   DESI bundle                    -0.043           0.131
   LRG2   DESI published                  0.239          -0.013
   ELG2   windowed                       -0.065           0.184
   ELG2   windowed, no l0xl2             -0.289           0.298
   ELG2   DESI bundle                    -0.294           0.352
   ELG2   DESI published                  0.168           0.075
    QSO   windowed                       -0.110           0.277
    QSO   windowed, no l0xl2             -0.190           0.324
    QSO   DESI bundle                    -0.190           0.296
    QSO   DESI published                 -0.017           0.149
```

One block controls both, in OPPOSITE directions, and the other four rho do not
move. Stop treating them as two problems.

Without the cross block EVERY covariance and EVERY tracer lands at
rho(qiso,qap) = -0.05 .. -0.29. That is the baseline from within-multipole
structure; all the positive rho DESI publish comes from l0 x l2.

### The LRG agreement is real in mechanism, fortunate in magnitude

Cross-block contribution vs what would be needed to reach DESI:

```
  tracer   contributes   needed
    BGS         +0.327   -0.059
   LRG1         +0.289   +0.257
   LRG2         +0.273   +0.294
   ELG2         +0.224   +0.457
    QSO         +0.080   +0.173
```

LRG1/LRG2 need ~+0.27 and get ~+0.28. ELG2 needs twice what it gets; QSO
likewise. So the suspicion that the LRG match is lucky is HALF right: the
mechanism is real and identified, but its amplitude is only correct where it
happens to be, and it under-delivers by ~2x on the sparse tracers. Do not quote
the LRG agreement as validation of the windowed covariance's correlation
structure.

### Why DESI's own covariance scores WORSE, which is the real clue

Same-k l0-l2 correlation (the diagonal of the cross block):

```
  tracer   windowed   DESI bundle       mean|corr| off-diagonal
    BGS      0.3531        0.1698        0.0210  vs  0.0821
   LRG1      0.2177        0.0001        0.0225  vs  0.0325
   LRG2      0.1569       -0.0116        0.0222  vs  0.0353
   ELG2      0.1846        0.0462        0.0142  vs  0.0311
    QSO      0.0909        0.0396        0.0041  vs  0.0362
```

DESI's bundle has essentially ZERO same-k l0-l2 correlation on LRG1, LRG2,
ELG2 and QSO, while carrying 1.5-9x MORE off-diagonal cross-correlation than
ours. Correlation has been moved OFF the diagonal. A Gaussian RSD covariance
cannot do that -- Cov(P0,P2) at fixed k is order 0.1-0.3 in correlation for any
realistic b and f, which is what our windowed matrix gives.

The bundles are `likelihood_spectrum-poles-**rotated**_syst-hod_..._thetacut0.05`.
A rotation is exactly the operation that redistributes correlation off the
same-k diagonal, and `core.py:835` already documents that these ship the ROTATED
window.

### The root inconsistency

`our_forecast` never passes `wmatrix` (grep: no hits in compare_to_desi.py; the
parameter defaults to None and core.py:824 calls the windowless path "what every
Fourier path in this repo has always been"). So:

```
  theory derivatives     UNCONVOLVED
  thecov windowed cov    covariance of the CONVOLVED estimator
  DESI bundle cov        covariance of the CONVOLVED AND ROTATED estimator
```

Neither pairing is self-consistent, and the bundle is the MORE mismatched of the
two because it carries a rotation our theory does not. That is why substituting
DESI's own covariance moves rho AWAY from DESI's published value -- the paradox
§124 recorded and could not explain. It is not evidence that our covariance is
better; it is evidence that both comparisons are basis-inconsistent and ours is
accidentally closer.

### The decisive experiment

Pass the bundle's rotated window matrix AND the bundle covariance, so theory and
covariance are both in the rotated basis, and see whether rho(qiso,qap) moves to
DESI's +0.21..+0.24 on LRG1/LRG2. Prediction: it does. `core.py:835-860`
already documents how to select the spectrum block on both axes, and warns of
the smoothed-derivatives/unsmoothed-covariance trap -- which is precisely what
this experiment is designed to close.

### BGS is separately explained and should not be scored

Appendix A, verbatim: *"the parameter alpha_AP is not well constrained, and the
information returned on DH/DM is highly affected by the flat prior between 0.8
and 1.2."* Measured, prior half-width 0.2 over DESI's own sigma(qap):

```
   BGS 2.17s   ELG2 3.13s   LRG1 3.42s   QSO 3.50s   LRG2 3.78s   LRG3 4.05s
```

BGS is the only tracer where the wall bites; everywhere else a flat prior at
>=3.1 sigma is nearly inert. A Fisher cannot reproduce a truncated posterior, so
BGS's rho(qiso,qap) = -0.137 is partly a boundary artifact and BGS should be
excluded from this comparison rather than counted as a failure. Consistent with
the bundle (widest covariance, closest to the wall) giving BGS +0.001 against
windowed's +0.249.

### What changed

Nothing in code. Diagnostics only.

### §127a — the rotated-basis experiment: confirmed, and it halves both residuals

Ran §127's decisive test. Bundle covariance paired with the bundle's ROTATED
window matrix (spectrum block selected on both axes per `core.py:835`), so
theory derivatives and covariance are in the SAME basis for the first time.

```
 tracer   configuration                    rho(qiso,qap)   rho(qiso,fsr)
   LRG1   bundle cov, UNCONVOLVED theory          -0.088           0.215
   LRG1   bundle cov + ROTATED window             +0.115           0.088
   LRG1   DESI published                          +0.211          -0.031

   LRG2   bundle cov, UNCONVOLVED theory          -0.043           0.131
   LRG2   bundle cov + ROTATED window             +0.168           0.015
   LRG2   DESI published                          +0.239          -0.013

   ELG2   bundle cov, UNCONVOLVED theory          -0.294           0.352
   ELG2   bundle cov + ROTATED window             -0.138           0.288
   ELG2   DESI published                          +0.168           0.075
```

Both pairs move toward DESI on every tracer, in the predicted direction, and
`rho(qiso,qap)` recovers DESI's SIGN on LRG1 and LRG2 where it was negative
before. |drho| over these six entries:

```
   before  0.299  0.282  0.462  0.246  0.144  0.277   mean 0.285
   after   0.096  0.071  0.306  0.119  0.028  0.213   mean 0.139   (-51%)
```

Gap closed: LRG2 75% / 81%, LRG1 60% / 52%, ELG2 34% / 23%. So the basis
inconsistency was roughly half of the residual on the two covariance-sensitive
pairs, and §124's reading -- "our covariance agrees better than DESI's own, so
the covariance is not what is wrong" -- was an artifact of scoring DESI's
covariance against an unconvolved theory. Given a consistent basis, DESI's
covariance behaves the way it should.

What survives is largest on ELG2 (0.306 on qiso-qap) and is not explained here.

### What this does NOT license

Our thecov windowed covariance is the covariance of the UNROTATED convolved
estimator, so it cannot be paired with the rotated window -- that pairing would
be a different inconsistency, not a fix. The windowed numbers in §127 stand as
measured, and the LRG agreement there is still amplitude-fortunate (§127).

For production the emulator cannot use the bundle covariance at all: it has to
vary with cosmology and N_tracers. The consistent options are (a) convolve the
theory with an UNROTATED DR1 window and keep thecov's covariance -- DESI do ship
non-rotated products (`covariance_spectrum-poles` without the rotated stem, see
`_cov_path`), so check whether a matching unrotated window exists; or (b) build
thecov's kernels in the rotated basis, which is much more work. (a) first.

Cost: the windowed-theory path is ~36 s/cosmology (`core.py:865`), against a
windowless build of a few seconds, so this is a real production decision and not
a free correctness fix.

### What changed

Nothing in code. Diagnostic only; `wmatrix` was already a parameter of
`build_shapefit_likelihood` and is still unused by `our_forecast`.

### §127b — correction: the rotation is a no-op, the CONVOLUTION is the whole effect

§127 and §127a framed the fix as "make theory and covariance share a basis" and
called the rotation the thing that mattered. That framing is wrong.

`F = D^T C^-1 D` is invariant under `D -> M D`, `C -> M C M^T` for ANY invertible
`M`. Checked numerically: relative difference 2e-13. So the rotation is pure
bookkeeping and cannot move a single sigma or rho. What it CANNOT survive is
being applied to one side only -- the same check with `C` transformed and `D`
left alone is off by a factor 580, and that is exactly what the `bundle` series
does.

The real content of §127a is that the derivatives get CONVOLVED at all. `W` is
72 x 1050 of rank 72: a projection, not a change of basis. It destroys
information, and no similarity transform of the covariance can compensate.

**Consequence, and it is a useful one.** Since `W_rot = M W_unrot` and
`C_rot = M C_unrot M^T`, the `bundle_rot` Fisher is identically

```
    (M W_unrot dP)^T (M C_unrot M^T)^-1 (M W_unrot dP)
        = (W_unrot dP)^T C_unrot^-1 (W_unrot dP)
```

i.e. §127a ALREADY reports the unrotated convolved answer for DESI's covariance.
The rotation cancels exactly. The suggestion at the end of §127a that a
non-rotated bundle needs fetching to get this number is withdrawn -- we have it.

**What the fetch is still needed for** is unchanged but the reason is different.
thecov's covariance is not `M`-related to DESI's; it is a different matrix. So
nothing cancels, and to convolve the theory into the representation thecov's
covariance describes we need the unrotated window itself (or `M`). Neither is on
disk: the standalone covariance products carry no window group, and only the
rotated likelihood bundles ship locally.

`M` is also not recoverable from the two covariance files we DO have. Both the
rotated and non-rotated 240x240 covariances are local, and `C_rot = M C_unrot M^T`
gives 240*241/2 = 28,920 equations for 240^2 = 57,600 unknowns -- underdetermined,
and determined only up to an orthogonal factor even in principle
(`M = C_rot^1/2 O C_unrot^-1/2`). Do not try to fit it.

### What changed

Nothing in code. §127's diagnosis of WHICH block matters (l0 x l2) stands, as do
all measured numbers in §127 and §127a; only the causal language changes, from
"basis mismatch" to "unconvolved derivatives".

### §127c — second correction: cross-series representation matching was never the goal

The last two entries drifted into arguing that thecov's covariance had to be put
into DESI's rotated representation. That is not a thing we want, and it produced
a bogus requirement (recover `M`) and a bogus recommendation (fetch a non-rotated
bundle from CFS). Both withdrawn.

**What is actually required.** `F = D^T C^-1 D` needs `D` and `C` to describe the
same observable WITHIN one series. It does not care what any other series uses.
Two internally-consistent series produce valid `sigma(theta)` and `rho(theta)` in
the same 4-parameter space, and those are directly comparable -- which is the
entire point of comparing two covariance methods. Representation is internal
bookkeeping and cancels (§127b).

Scored against that standard:

```
  series        D                      C                          consistent?
  bundle        unconvolved dP         convolved+rotated (DESI)    NO
  bundle_rot    W_rot dP               convolved+rotated (DESI)    YES
  windowed      unconvolved dP         convolved (thecov)          NO
  ours          unconvolved dP         unconvolved Gaussian        YES
```

So `bundle_rot` and `ours` are the two legitimate series today, and the headline
comparison we actually want -- analytic windowed Gaussian vs DESI's mocks -- is
between `bundle_rot` and a FIXED `windowed`, which does not exist yet.

**The fix needs no DESI file.** `windowed` is broken internally, so it needs its
OWN window matrix: the unrotated `W` for the same footprint whose randoms
generated thecov's kernels. `pypower` 1.0.0 is in the env with
`CatalogSmoothWindow` -> `PowerSpectrumSmoothWindowMatrix`, and
`bao/windowed_cov._load_randoms` already reads exactly the catalogue it would
run on. Compute it once per tracer, cache it beside the kernels, frame-fix it
the way §122 frame-fixes the kernels.

This is also cleanly inside policy: randoms-derived survey geometry is the
carve-out the no-fudge-factors rule already permits (amended 2026-08-11), and it
is the same object thecov's kernels already are.

**Do not** use DESI's rotated `W` with thecov's covariance. That is the
one-sided transform §127b measured at 580x in the toy check, and it would be a
worse error than the one it was meant to fix.

### Status of the numbers

Everything measured in §127/§127a stands. What changes is which series to
believe: `bundle_rot` is trustworthy, `bundle` is not, `windowed` is not until it
has its own window matrix, and the §127 finding that the l0 x l2 block controls
`rho(qiso,qap)` and `rho(qiso,f_sigmar)` is unaffected either way.

### What changed

Nothing in code.

### §127d — the window-matrix ingredients ARE in the cached kernels (partial result)

Checked whether a signal-side window matrix can be built from what we already
have on disk, rather than a fresh pypower pass over 37M randoms.

**Confirmed.** `kernels_LRG2_n1.0_kmin0.01.npz` (91 MB) unpickles to a
`SurveyGeometry` carrying `_W` with **22 entries of the 22-family** — `22`,
`22xx` … `22xyzz`, every term `compute_window_power` needs for `W22_L0/L2/L4`.
Running that algebra off the cache takes **0.0 s and never touches the randoms**.
So the ingredients are there, as hoped.

**Two gaps, both minor.**

- `_I` unpickles EMPTY, so `I('22')` and `I('34')` — the normalisation and the
  shot-noise subtraction — still need the randoms. Not a real obstacle:
  `windowed_cov` already reattaches them for `_shotnoise_ratio`.
- No 10-family FFTs are cached (0 entries). `compute_window_power` wants them,
  but only for the W10 blocks (indices 3-15), which are covariance-side. The
  signal window needs only indices 0-2, i.e. `W22_L0 x W22_L{0,2,4}`. So call
  the W22 algebra directly rather than `compute_window_power`.

**The open question, and it is the one that decides feasibility.** The FFT grid
is `nmesh=50` on a `boxsize=7854` box: `kfun = 8.0e-4`, `k_Nyquist = 0.0200`.
Our fit range runs to `k = 0.20`. Whether that grid resolves enough of the
window for a signal matrix depends on how compact the window is in k, and I did
NOT establish it. My quick profile of `|W22(k)|^2` returned a half-max at
k = 0.018 and zero power below k = 0.005, which cannot be right for a survey
window — it must peak at k -> 0. That is a misreading of thecov's FFT layout or
bin assignment on my part, not a measurement. Do not carry those numbers
forward.

**Next step, and the validation is free.** Build the matrix, then check it
against DESI's own `W_rot`, which we already have locally. §127b established
that the rotation cancels in the Fisher, so `W_rot` carries the same information
as an unrotated window up to `M` — enough to test whether a cache-built window
reproduces DESI's convolution. That is a real external check, not a self-
consistency one, and it should come BEFORE wiring the window into production.

Cost if the cache route works: seconds per tracer, versus a `CatalogSmoothWindow`
pass over 10-37M randoms.

### What changed

Nothing in code. Investigation only.

### §127e — Nyquist settled: the RANGE is fine, the RESOLUTION is the real limit

§127d's bad profile was my bug, found and fixed. `g.is_kbins_set` is already True
on a loaded kernel file — the geometry carries the FIT bins from kernel
generation (`kmin=0.010, kmax=0.200, dk=0.0050`), so
`if not g.is_kbins_set: set_kbins(...)` never fires and `g.kedges` is the fit
grid, not a window grid. I was binning a window that lives below k=0.02 onto
edges starting at 0.01, i.e. profiling only its tail. **Always pass explicit
edges when binning the window; do not reuse `g.kedges`.**

Redone on the window's own fundamental grid (`kfun = 8.0e-4`, `kNyq = 0.0200`),
`|W22(k)|^2` normalised to peak:

```
    k=0.00000  ( 0.0 kfun)   1.0000
    k=0.00113  ( 1.4 kfun)   0.2844      <- half-max
    k=0.00273  ( 3.4 kfun)   0.0939
    k=0.00757  ( 9.5 kfun)   0.0082
    k=0.01238  (15.5 kfun)   0.0010
    k=0.01958  (Nyquist)     0.00011     <- 4 decades down
```

k^2-weighted, 86.7% of the window sits below k=0.010 and effectively all of it
below 0.020. It peaks at k=0 as a survey window must.

**The range question is answered: k_Nyquist = 0.020 is sufficient.** The window
matrix needs the window resolved in `|k - k'|`, NOT out to the fit `kmax`. The
mixing kernel is nonzero only where the window has support, measured here as
`|dk| <~ 0.012`, which sits comfortably inside 0.020 with four decades of margin.
Reaching observed `k = 0.20` is a statement about the THEORY axis (which must
span roughly `0.2 +- 0.012`), not about the window's own grid. This is the same
reason thecov's covariance kernels are valid on this grid: they couple bins
separated by less than the window width too.

**The real limit is resolution, not Nyquist.** The window's half-max is at
1.4 `kfun`, so its core is sampled by only ~3 grid cells. Implied effective
survey scale `2*pi/1.1e-3 ~ 5700 Mpc/h` against the 7854 box, which is
self-consistent, but it means the window profile is coarsely sampled and any
matrix built from it inherits that. It also means the LOW fit bins are where
this bites: at `k = 0.020` the window mixes in `k' ~ 0.008-0.032`, a ~60%
relative spread, so the first few bins are heavily convolved.

**Verdict.** The cache route is viable and the Nyquist ceiling is not the
obstacle. Whether ~3-cell sampling is accurate enough is an accuracy question,
not a feasibility one, and it is exactly what the §127d validation answers:
build the matrix from cache and compare against DESI's local `W_rot`. Do that
before wiring anything into production. If sampling proves too coarse the fix is
a larger `nmesh` on the FFT step alone -- which does NOT require regenerating the
covariance kernels, only re-running `compute_cartesian_ffts`.

### What changed

Nothing in code. §127d's profile numbers are retracted and replaced by the table
above.

### §127f — pypower is the wrong tool for this; build the kernel in Fourier space

Checked the integration route before committing to it.
`PowerSpectrumSmoothWindowMatrix(kout, projsin, ..., k=None, sep=None, window=...)`
documents `k` as *"Wavenumber for Hankel transforms; must be log-spaced"*. It
goes `P_W(k) -> Q(s) -> W(k,k')` through configuration space, and expects a
window measured over many decades in k -- which is exactly why
`CatalogSmoothWindow` stitches several box sizes together.

What we have cached is ONE box: linear spacing, `kfun = 8.0e-4`, 25 points,
`0 -> 0.02`. That is not a drop-in for a log-spaced multi-decade Hankel input,
and forcing it would be a dynamic-range fight with no upside.

**Build the mixing kernel directly in Fourier space instead.** `W_ll'(k,k')` is
a convolution against the window multipoles, and §127e establishes it has
support only for `|k-k'| <~ 0.012` -- entirely inside the cached grid. No
configuration-space round trip is needed, and the conventions then match
thecov's covariance kernels BY CONSTRUCTION, since both are contractions of the
same cached `_W` 22-family. That convention match is the whole point: the
failure being fixed is that our derivatives and our covariance describe
different observables, so deriving both from the same arrays is the direct route
to consistency, and going out to pypower would reintroduce exactly the
convention risk we are trying to remove.

Remaining work, in order: (1) the k-space kernel from `W22_L0/L2/L4`, (2)
normalise with `I('22')` (needs randoms reattached -- `windowed_cov` already
does), (3) validate against DESI's local `W_rot` per §127d, (4) only then wire
into `our_forecast` behind a flag.

### Status of the target comparison

`bundle_rot` is internally consistent and ready. `windowed` is not, and cannot
be until the above lands. So the comparison this whole thread is aiming at --
analytic windowed Gaussian vs DESI's mocks, both self-consistent -- is NOT
available yet. Do not run it against the current `windowed` series and report
the result.

### What changed

Nothing in code.

## §127g — the point: unconvolved derivatives make us 25-32% over-optimistic on qiso and qap

"What is the point of this" is a fair question and the answer was missing a
number. §127a measured the rho impact of convolving the derivatives; nobody had
measured the SIGMA impact. Here it is, DESI bundle covariance held fixed, only
the derivatives changing:

```
             sigma ratio, convolved / unconvolved        convolved / DESI
  target      LRG1     LRG2     ELG2              LRG1     LRG2     ELG2
  qiso       1.317    1.295    1.148             1.202    1.043    1.113
  qap        1.247    1.274    1.072             1.123    0.935    0.943
  f_sigmar   1.084    1.051    0.957             1.119    1.042    1.047
  m          1.107    1.033    1.035             1.141    0.957    1.201
```

**Convolving the derivatives inflates sigma(qiso) and sigma(qap) by 25-32% on
the LRGs.** The amplitude targets barely move (3-11%). That is not a cosmetic
correction: it is the same order as the ~30% "optimism" and the +-15%
dense-vs-sparse residual that §94/§95/§122 have been chasing, and it points the
right way -- we are too TIGHT, and convolution loosens exactly the two
parameters that were too tight.

And the self-consistent pairing lands: LRG2 comes in at **1.043 / 0.935 / 1.042 /
0.957 of DESI on all four**, inside 6.5%. LRG1 sits 1.12-1.20, ELG2 0.94-1.20.
Nothing in this pipeline has previously reproduced DESI's ShapeFit sigmas that
closely.

### So the point is not the comparison

Production builds EVERY covar label the broken way. `our_forecast` never passes
`wmatrix`, so `_sf_fisher_reduction` sees unconvolved derivatives against
thecov's windowed covariance -- the same inconsistency, in the labels themselves,
not just in our DESI check. On this evidence the emulator is systematically
over-optimistic on the two distance parameters by roughly a quarter, and six of
its ten targets (the rho) shift by 0.1-0.2 as well.

### The honest caveat

All of the above is measured with DESI's covariance. Production uses thecov's.
Derivative smoothing is a property of the DERIVATIVES, not the covariance, so
the ~1.3x on qiso/qap should largely carry over -- but "should" is a hypothesis,
and it is precisely what building the k-space kernel (§127f) would test. It is
possible that thecov's covariance plus our own window does NOT land as well as
DESI's covariance plus DESI's window does; that would itself be informative,
since the two are meant to be the same object.

### What changed

Nothing in code. This entry is the justification for §127f's build, and the
number to quote when deciding whether to spend the time.

### §127h — the windowed-theory path is FREE, and core.py's cost note was wrong

`core.py` justified staying windowless with "it is worth ~36 s/cosmology". That
number is wrong and had been standing as the reason not to do the thing §127g
says we should do.

Measured on LRG2, REPT, identical settings apart from `wmatrix`:

```
    windowless           build 7.2 s   Fisher 7.2 s   TOTAL 14.3 s
    with window matrix   build 6.9 s   Fisher 6.8 s   TOTAL 13.6 s
    overhead factor 0.95x  -- i.e. none
```

The REPT loop integrals dominate either way; evaluating the theory on the
window's finer k-grid is lost in the noise. Projected over a 512-sample x
6-tracer covar dataset: 12.2 h windowless vs 11.6 h windowed. Cost is not a
consideration. Note corrected in `core.py`.

### What production actually needs

`D = W . dP/dtheta` paired with thecov's windowed `C`, with `W` built from the
SAME cached `_W` 22-family the kernels come from (§127f), so the two describe
one observable by construction.

Settled:

- **Frame.** The window is fiducial-frame geometry, which is already the
  convention -- window and FKP volume are both frame-fixed at `_FID`, cosmology
  entering only through P and AP. No new mixing.
- **Cost.** None, per above.

Open, and it is the §122 problem again:

- **N_tracers dependence.** `W22` is an FFT of the randoms weighted by
  `n(z) w_FKP^2`, and `w_FKP` depends on `n_bar` and hence on `N_tracers`. So the
  window SHAPE moves across the design box exactly as the covariance kernels do.
  §122 solved that for the kernels with a randoms-derived `(1, r, r^2)` shot-noise
  rescale off a single frozen kernel set; the window needs the analogous
  treatment, and whether one frozen `W` plus a rescale suffices has to be
  measured the same way -- build `W` at two densities and compare.

### What changed

- `shapefit/core.py`: the stale ~36 s/cosmology note replaced with the measured
  0.95x, since that sentence was the standing justification for windowless
  production.

## §128 — building the production window: two thirds done, one wiring bug open

Attempt at the deliverable: production config (thecov windowed covariance) with
CONVOLVED derivatives, against DESI published and against the DESI syst bundle.

### The window itself: BUILT, and cheap

`pypower.CatalogSmoothWindow` on the same randoms `thecov_kernels._load_randoms`
supplies, weights `WEIGHT * WEIGHT_FKP`, three box sizes stitched with
`concatenate_x(frac_nyq=0.9)`:

```
   LRG2, 10,358,103 randoms
     boxsize 60000 nmesh 256   kfun 1.05e-4   k -> 0.0132   30 s
     boxsize 20000 nmesh 256   kfun 3.14e-4   k -> 0.0397   30 s
     boxsize  5000 nmesh 256   kfun 1.26e-3   k -> 0.1590   30 s
     concatenated: k 0 -> 0.144, 278 bins, projs l = 0,2,4,6,8
```

**90 s per tracer.** The §127d/e worry about reusing the cached FFTs is moot --
computing the window properly from the randoms is cheap enough that the cache
shortcut is not worth its accuracy risk. Drop that idea.

### pypower 1.0.0 bug, worked around

`PowerSpectrumSmoothWindowMatrix.__init__` with `k` given and `sep=None` hits
`smooth_window.py:1199`:

```python
    self.sep = xy / self.kin[::-1]      # self.kin is NEVER assigned
```

It should be `self.k`. Pass BOTH `k` and `sep = 1.0/k[::-1]`, which satisfies its
own `k * sep[::-1] = const` check with `xy = 1`, and the third branch is taken
instead.

### OPEN: the matrix orientation into desilike

`PowerSpectrumSmoothWindowMatrix(kout, projsin=(0,2,4), projsout=(0,2), ...)`
returns `.value` of shape **(4545, 72)** -- pypower's `theory @ W` convention
(4545 = 1515 input k x 3 projections; 72 = 2 ells x 36 kout). desilike's
`wmatrix` path wants `measured = W @ theory`, i.e. `(72, n_theory)`, and reads
`wmatrix.theory.ells` (core.py:838), which is the lsstypes interface.

Handed the pypower object directly, desilike does NOT raise -- it silently
produces a degenerate observable and every sigma comes back **0.00000**. That
silence is the dangerous part: a wrong window here does not announce itself.

Fix is one of: transpose and wrap in the interface desilike expects; convert to
an `lsstypes.WindowMatrix`; or find desilike's native pypower entry point. NOT
yet resolved.

### What the run DID establish (LRG2)

```
   config          mean|drho|   mean|sigma/DESI - 1|
   prod NOW           0.1178                 0.2968
   prod FIXED          n/a                      n/a    <- wiring bug
   bundle_rot         0.0968                 0.0482
```

`bundle_rot` -- DESI's covariance with DESI's window, fully self-consistent --
lands within **4.8% on sigma** and **0.097 on rho**. That is the best this
pipeline has managed, and it is the target `prod FIXED` has to be measured
against. `prod NOW` sits at 29.7% on sigma, consistent with §127g's 25-32%.

### What changed

Nothing in code; the window build and comparison live in scratch until the
orientation bug is fixed. Do NOT quote a `prod FIXED` number: there isn't one.

### §128a — the deliverable: production with convolved derivatives, six tracers

Window matrices built for all six tracers (~90 s each) and the forecast rerun.
`prod NOW` = production today. `prod FIXED` = thecov's windowed covariance WITH
convolved derivatives. `bundle_rot` = DESI's covariance with DESI's window,
fully self-consistent.

```
 sigma ratio to DESI published (1.000 = exact)
 tracer         cfg      qiso       qap  f_sigmar         m
    BGS    prod NOW     0.441     0.698     0.715     0.529
    BGS  prod FIXED     0.648     0.967     0.915     0.624
    BGS  bundle_rot     0.969     1.312     1.266     0.840
   LRG1    prod NOW     0.767     0.782     0.840     0.925
   LRG1  prod FIXED     1.069     1.070     1.063     1.062
   LRG1  bundle_rot     1.202     1.123     1.119     1.141
   LRG2    prod NOW     0.626     0.653     0.780     0.754
   LRG2  prod FIXED     0.878     0.905     0.988     0.865
   LRG2  bundle_rot     1.043     0.935     1.042     0.957
   LRG3    prod NOW     0.580     0.566     0.728     0.685
   LRG3  prod FIXED     0.759     0.725     0.872     0.758
   LRG3  bundle_rot     0.863     0.768     0.958     0.779
   ELG2    prod NOW     0.590     0.544     0.708     0.872
   ELG2  prod FIXED     0.712     0.644     0.780     0.941
   ELG2  bundle_rot     1.113     0.943     1.047     1.201
    QSO    prod NOW     0.677     0.708     0.629     0.858
    QSO  prod FIXED     0.792     0.810     0.694     0.922
    QSO  bundle_rot     1.140     1.142     1.030     1.203

 mean |sigma/DESI - 1|                  mean |drho|
 tracer     NOW     FIX     BUN        NOW     FIX     BUN
    BGS   0.404   0.212   0.192     0.2543  0.2329  0.1874
   LRG1   0.171   0.066   0.146     0.0814  0.0857  0.0959
   LRG2   0.297   0.091   0.048     0.1178  0.1196  0.0968
   LRG3   0.360   0.222   0.158     0.0885  0.0852  0.0918
   ELG2   0.322   0.231   0.104     0.1664  0.1542  0.1632
    QSO   0.282   0.196   0.129     0.1227  0.1321  0.1180
   MEAN   0.306   0.169   0.130     0.1385  0.1350  0.1255
```

### Three readings, and the third is the one that matters

**1. Convolving the derivatives nearly halves the sigma error: 30.6% -> 16.9%.**
It improves EVERY tracer (BGS 0.404->0.212, LRG2 0.297->0.091) and the direction
is right -- `prod NOW` is below DESI on all 24 tracer-target entries, and the
fix moves them up. This is the largest single improvement recorded in this file.

**2. It does essentially nothing for rho: 0.1385 -> 0.1350.** So the residual rho
disagreement is not the window either, on top of not being the covariance
(§124), the basis (§126b/§127b) or the l0xl2 block alone (§127). After §126b the
chains sit at 0.092; the Fisher does not, and the gap between them is the
estimator. Judge rho on the chains.

**3. The covariance comparison is finally apples-to-apples, and our analytic
Gaussian is close but not equal.** `prod FIXED` (thecov) 16.9% vs `bundle_rot`
(DESI mocks) 13.0%. Both now have convolved derivatives, so the ~4-point gap
isolates the COVARIANCE -- the number this whole thread was after. Our windowed
analytic Gaussian is modestly worse than DESI's mock covariance, not the
factor-level discrepancy §124's mixed-basis scoring implied.

Note the residual 13.0% floor under `bundle_rot`: with DESI's own covariance AND
DESI's own window we are still 13% off, so that much is neither covariance nor
window. Projection effects and Fisher-vs-MCMC are what remain.

### What changed

- `shapefit/window_matrix.py`: NEW. `build_window` (randoms -> smooth window,
  3 stitched boxes, ~90 s) and `load_wmatrix` (normalised matrix on the fit
  grid). Both traps documented in the docstring -- the pypower 1.0.0 `self.kin`
  bug, and the normalisation, which desilike does NOT raise on: it silently
  returns theory ~1e9 and sigmas that print as 0.00000.
- Windows cached at `emulator/shapefit/window_matrices/win_{tracer}.npy`.
- Verified the repo module reproduces the scratch numbers exactly
  (LRG2 sigma [0.01473 0.04787 0.05238 0.05972]).

Not yet wired into `our_forecast` by default -- that flips every covar label and
is a regeneration decision.

## §129 — 48 chains on the two corrected configurations: rho reaches 0.077

First MCMC run with the derivatives CONVOLVED (§128a) on both series, 6 tracers
x 4 seeds x 2 configs, 2000 iterations, `dr1_map` cosmology.

```
 DESI full syst bundle + its window        thecov windowed + our window
 tracer  est      qiso   qap   fsr     m   tracer  est      qiso   qap   fsr     m
   BGS   Fis     1.011 1.370 1.318 0.856     BGS   Fis     0.932 1.362 1.263 0.802
         MC      1.298 1.066 1.117 0.879           MC      1.087 1.023 0.982 0.676
  LRG1   Fis     1.256 1.155 1.136 1.159    LRG1   Fis     1.562 1.584 1.504 1.385
         MC      1.332 1.229 1.138 1.068           MC      1.769 1.450 1.238 1.189
  LRG2   Fis     1.068 0.971 1.038 0.970    LRG2   Fis     1.280 1.352 1.386 1.116
         MC      1.153 1.060 1.008 0.916           MC      1.368 1.391 1.218 0.873
  LRG3   Fis     0.877 0.792 0.959 0.790    LRG3   Fis     0.981 0.952 1.083 0.895
         MC      0.930 0.890 0.945 0.722           MC      1.040 1.011 0.980 0.751
  ELG2   Fis     1.124 0.971 1.178 1.323    ELG2   Fis     0.748 0.675 0.784 0.960
         MC      1.222 1.105 1.038 0.978           MC      0.747 0.704 0.621 0.578
   QSO   Fis     1.198 1.178 1.028 1.233     QSO   Fis     0.953 0.956 0.790 1.040
         MC      1.304 1.281 1.033 1.198           MC      1.006 1.034 0.766 0.711

                    mean |sigma/DESI-1|        mean |drho|
 DESI bundle        Fisher 0.149  MCMC 0.141   Fisher 0.1237  MCMC 0.0768
 thecov + our win   Fisher 0.229  MCMC 0.226   Fisher 0.1412  MCMC 0.1238
```

Seed rms on sigma is 3.6-5.7%, so the seed sweep was worth keeping: it is a
third to a half of the residual we are reading.

### The estimator is what fixes rho, and only for the faithful configuration

`rho` on the DESI bundle goes **0.1237 -> 0.0768** between Fisher and MCMC --
the best agreement recorded in this file, against a mean |rho_DESI| of 0.2583,
i.e. 30% relative. §126b predicted exactly this: DESI publish a Gaussian fit to
a MARGINAL posterior, and a Fisher cannot reproduce one. Judge rho on chains.

The same swap on thecov's covariance buys much less: 0.1412 -> 0.1238. So the
estimator only pays off once the covariance is DESI's, which says the residual
rho on our series is covariance-driven rather than estimator-driven.

**sigma is nearly estimator-independent** (0.149->0.141, 0.229->0.226). Fisher
is fine for the four sigmas and wrong for the six rho -- a clean split, and it
means the emulator's sigma labels do not need chains.

### Cosmology caveat on these ratios

These run at `dr1_map`; §128a's table is at the FIDUCIAL. The same thecov
configuration reads 0.169 there and 0.229 here. Do not mix the two tables --
compare each chain against the `fisher` block stored inside its own JSON, which
is computed at the chain's own cosmology.

### Operational notes

- Rate measured at 9.6 s/iteration with 24 jobs. The 10000-iteration ceiling
  first launched was therefore 26.7 h; relaunched at 2000 (~7 h for both
  configs at 48 jobs). Nothing converged -- `tau` 133-179, `n/tau` ~11, same
  regime as run_s117. Treat as seed-scattered estimates.
- Both sweeps wrote IDENTICAL json/npz paths and would have clobbered each
  other; caught mid-run, harvested per-config into `logs/run_desi_full/` and
  `logs/run_ours_win/`, and fixed at source (cce44f1).

### What changed

- `shapefit/comparison_plots.py`: `bundle_full` series (f807ddd).
- Plots: `shapefit_{forecast_comparison_dr1,rho_vs_desi}_by-cov_windowed_conv_bundle_full.png`

### §129a — correction: sigma is NOT estimator-independent

§129 concluded "sigma is nearly estimator-independent ... the emulator's sigma
labels do not need chains". That is wrong, and it came from reading an aggregate
that cancels.

`mean |sigma/DESI - 1|` moves only 0.149 -> 0.141 (DESI bundle) and
0.229 -> 0.226 (thecov). But that is agreement with DESI, not the size of the
estimator shift. Measuring the shift directly, `mean |MCMC/Fisher - 1|`:

```
                       qiso    qap    fsr      m   overall   max entry
  DESI bundle         11.0%  12.1%   5.4%   8.9%     9.3%       28.4%
  thecov + our win     8.1%   9.2%  14.3%  23.2%    13.7%       39.8%
```

Individual sigmas move 9-14% on average and up to 40% (ELG2 sigma(m)). Seed rms
is 3.6-5.7%, so this is 2-3x the noise. The aggregate barely moved because the
shifts go BOTH WAYS -- some targets toward DESI, some away -- not because the
estimator is irrelevant.

The shifts are also SYSTEMATIC per target, which rules out scatter:

```
  sigma(m)     MCMC/Fisher  0.60-0.86 on thecov   -- MCMC consistently TIGHTER
  sigma(qiso)  MCMC/Fisher  1.06-1.28             -- MCMC consistently LOOSER
```

A Fisher over-estimates sigma(m) and under-estimates sigma(qiso), coherently
across tracers and both covariances.

**Consequence for the emulator.** Its covar labels are Fisher sigmas. If the
target quantity is the marginal-posterior sigma -- which is what DESI publish
and what a forecast consumer will assume -- those labels carry a systematic
9-14% per-target error, up to 40%. §129's "do not need chains" is retracted.

Chains per design point are not affordable (2000 iterations x 48 jobs was ~7 h
for SIX cosmologies). The tractable options are a Fisher->MCMC correction factor
per target calibrated on these 48 chains, or accepting the bias and documenting
it. Neither is free, and the choice has not been made.

## §130 — a single metric for method-vs-DESI agreement, and the four-way ranking

`comparison_plots.py score --cov-series ...` now reports three numbers per
method. The first two were already in use; the third is new and is the one to
rank on.

```
  method                                 est   |sigma/DESI-1|   |drho|   Jeffreys D
  desilike no-window Gaussian         Fisher            0.188   0.1363        1.448
  thecov windowed cov  [old prod]     Fisher            0.306   0.1385        2.684
  thecov windowed + our window        Fisher            0.169   0.1350        1.381
  thecov windowed + our window          MCMC            0.226   0.1238        1.325
  DESI full syst bundle + its window  Fisher            0.140   0.1228        0.478
  DESI full syst bundle + its window    MCMC            0.141   0.0768        0.308
```

`D_J = KL(ours||DESI) + KL(DESI||ours) = 0.5[tr(B^-1 A) + tr(A^-1 B) - 2k]` for
the two zero-mean 4x4 Gaussians. It is the honest single number because an
emulator consumer draws from the FULL 4x4, not from four sigmas and six rho
separately -- and because sigma and rho can trade against each other, which the
table shows happening twice.

### What the ranking says that the sigma column does not

**1. The window fix is worth 2x, not the 1.8x sigma suggested.** Old production
2.684 -> fixed 1.381. Reading only the sigma column (0.306 -> 0.169) understates
it, because the window also improves orientation.

**2. The unwindowed Gaussian BEATS old production** (1.448 vs 2.684) -- §108's
warning, now quantified. Its ~30% inflation accidentally compensates for the
missing window. The FIXED windowed series finally overtakes it, but only just
(1.381 vs 1.448), which is a thin margin for a construction that is physically
right against one that is physically wrong. Do not treat the unwindowed series
as a fallback: it is right for the wrong reason and will not stay close.

**3. sigma and rho disagree about the MCMC on thecov.** sigma gets WORSE
(0.169 -> 0.226) while rho gets better (0.1350 -> 0.1238) and D_J improves
slightly (1.381 -> 1.325). Any one-number summary built on sigma alone would
have called that a regression.

**4. The estimator only pays once the covariance is right.** DESI bundle
0.478 -> 0.308 with chains; thecov 1.381 -> 1.325. Same conclusion as §129,
now visible in a metric that includes orientation.

### ⚠️ Confound in the Fisher-vs-MCMC rows

The Fisher rows are computed at the FIDUCIAL and the MCMC rows at `dr1_map`
(§129). So a Fisher->MCMC comparison WITHIN a method mixes the estimator with a
cosmology change, and the thecov sigma regression above is partly that. The
comparison ACROSS methods at fixed estimator is clean, since every row of a
given estimator sits at the same cosmology. Fixing this needs the Fisher series
recomputed at `dr1_map`; not done.

### What changed

- `shapefit/comparison_plots.py`: `score_vs_desi()` and a `score` subcommand;
  `_parse_cov_series()` factored out so `score` and `rho` cannot drift.

### §130a — calibrating D_J, and what it says about where the residual lives

`D_J` is dimensionless, so anchor it on the one case with an obvious meaning: a
pure uniform sigma scale error `c` (no orientation error at all) gives
`D_J = 0.5 k (c^2 + 1/c^2 - 2)` with `k = 4`. Inverting:

```
  method                        D_J     equivalent UNIFORM sigma error
  DESI bundle + MCMC          0.308                 21.5%
  DESI bundle + Fisher        0.478                 27.4%
  thecov + our window MCMC    1.325                 48.7%
  thecov + our window Fisher  1.381                 49.8%
  unwindowed Gaussian         1.448                 51.2%
  thecov, no window [old]     2.684                 73.5%
```

**The equivalent is much larger than the measured sigma error, and the gap is
the point.** `thecov + our window` has a mean |sigma/DESI-1| of 0.169 but a 4x4
mismatch equivalent to a 50% uniform sigma error; the DESI bundle has 0.141
against 21.5%. The excess is orientation (the six rho) plus per-target scatter,
neither of which the sigma column charges for.

So **the residual is now dominated by the shape of the 4-D ellipsoid, not its
size**, in every method. Further work on sigma buys less than the sigma column
implies. This is the quantitative form of what §129/§129a found qualitatively:
sigma is close and rho is not.

Caveat on reading the equivalence: it maps a scalar onto a scalar, so it is a
reference point, not a decomposition. A method with 20% sigma error and perfect
rho, and one with perfect sigma and badly wrong rho, can share a D_J.

### §130b — the 4x4 is a Gaussian APPROXIMATION, and the posterior is not Gaussian

`D_J` (§130) compares two 4-dimensional Gaussians. That is coherent only because
all three sides make the same approximation: the Fisher can express nothing else
(a quadratic `log L` IS a Gaussian), `mcmc.summarize` keeps only `np.cov` of the
chain, and Appendix A opens "Here we report the **Gaussian approximation** of the
ShapeFit covariances". Like-for-like -- but blind to whatever the approximation
discards.

Measured on the chains (4 seeds concatenated per tracer, 153,600 samples):

```
  target      mean |skew|   mean |excess kurtosis|
  qiso              0.135                    0.103
  qap               0.195                    0.300
  f_sigmar          0.226                    0.147
  m                 0.190                    0.482
```

`tau ~ 140`, so the effective n is ~1097 and the Gaussian null is skew rms
0.074, excess-kurtosis rms 0.148. Against those, `qap`, `f_sigmar` and `m` are
2.6-3.1 sigma non-Gaussian.

**The signs are systematic across all six tracers**, which rules out scatter:
`skew(m) < 0` on 6/6, `skew(f_sigmar) > 0` on 6/6, `skew(qiso) > 0` on 6/6,
`excess kurtosis(m) > 0` on 6/6 (up to +0.799 on LRG1).

### Why this matters beyond bookkeeping

`m` is the most non-Gaussian target, and `m` plus `alpha_AP` are exactly the two
DESI name in §5 as carrying the ShapeFit projection offset -- their stated reason
for not using ShapeFit for cosmological inference. So the skew we measure is
plausibly the same effect, seen directly rather than inferred.

Consequences, in order of how much they should change behaviour:

1. **The emulator's 4x4 target is a lossy summary of a skewed posterior.** Six of
   ten targets are correlations of a distribution that is not elliptical. A
   consumer drawing Gaussian samples from the emulated 4x4 gets the wrong tails
   in `m` regardless of how well sigma and rho are reproduced.
2. **`D_J` cannot see this**, and neither can any sigma/rho metric. §130a put the
   residual in "orientation rather than scale"; part of that orientation residual
   may BE the non-Gaussianity, since the covariance of a skewed distribution
   depends on how it is summarised.
3. It is NOT a reason to distrust §129/§130. Both sides are summarised the same
   way, so the comparison stands. It bounds what the comparison can establish.

Not chased. Quantifying how much of the rho residual is non-Gaussianity would
need the DESI chains, which are not public -- only their Gaussian summary is.

### §130c — the cosmology confound removed, and it flips a conclusion

§130's Fisher rows were at the FIDUCIAL and its MCMC rows at `dr1_map`, so
Fisher-vs-MCMC within a method mixed estimator with cosmology. No recomputation
was needed to fix it: each chain JSON already stores a `fisher` block evaluated
at the chain's own cosmology. Scoring both from the JSONs:

```
  method                              est   |sig/DESI-1|   |drho|     D_J
  DESI full syst bundle + its window  Fisher        0.149   0.1237   0.510
  DESI full syst bundle + its window    MCMC        0.141   0.0768   0.308
  thecov windowed + our window        Fisher        0.229   0.1412   1.080
  thecov windowed + our window          MCMC        0.226   0.1238   1.325
```

Per tracer:

```
                DESI bundle              thecov + our window
  tracer    Fisher    MCMC             Fisher    MCMC
     BGS     0.916   0.434 better       1.295   1.584 WORSE
    LRG1     0.381   0.351 better       1.320   1.218 better
    LRG2     0.279   0.090 better       0.774   0.768 better
    LRG3     0.565   0.346 better       0.574   0.830 WORSE
    ELG2     0.565   0.214 better       1.834   2.493 WORSE
     QSO     0.355   0.413 WORSE        0.687   1.054 WORSE
    mean     0.510   0.308              1.080   1.325
  median     0.473   0.349              1.034   1.136
```

**The conclusion flips for thecov.** §130 reported 1.381 -> 1.325 and called it a
slight improvement. At matched cosmology it is **1.080 -> 1.325, a degradation**,
on 4 of 6 tracers, with the median moving the same way. Not an outlier: the worst
tracer contributes 31% of the mean, so no single case drives it.

### What that means

With DESI's covariance the MCMC IMPROVES the 4x4 match (5/6 tracers). With ours
it DEGRADES it, while still improving rho (0.1412 -> 0.1238). The two facts
together say the Fisher is FLATTERING our covariance: its Gaussian-at-the-peak
approximation lands closer to DESI's Gaussian summary than the true marginal
posterior of our own likelihood does. Two errors partially cancel -- structurally
the same story as §130's finding that the unwindowed Gaussian beats old
production.

So **the MCMC is the better estimator and it EXPOSES our covariance's error
rather than fixing it.** Quoting Fisher numbers for thecov overstates how well
that covariance does. Any future comparison of our covariance against DESI should
be run on chains, not on the Fisher.

Note also that thecov's Fisher is much more cosmology-sensitive than the DESI
bundle's: 1.381 (fiducial) vs 1.080 (dr1_map), against 0.478 vs 0.510. Worth
remembering before quoting a single D_J for it.

### What changed

Nothing in code. `score_vs_desi` still computes its Fisher rows at the fiducial;
scoring both estimators from the JSONs is a scratch analysis. Wiring a
`--cosmology` through `_cov_series_targets` would make `score` do this directly.

### §130d — thecov's honest score is 1.325, not 1.080

Two housekeeping conclusions, both from §130c's matched-cosmology numbers.

**1. The `windowed` series is retired from method comparisons.** It is not a
method, it is the §127c defect: a windowed covariance scored against
UNCONVOLVED derivatives. Plotting it beside real candidates implies it is an
option. Its numbers stay in this file as history -- §130's finding that the
unwindowed Gaussian (1.448) beats it (2.684) is a real diagnostic of how much
the missing window cost -- but it should not appear in a ranking figure again.

**2. thecov + our window scores 1.325, and that is the number to quote.**
At matched cosmology the MCMC moves it 1.080 -> 1.325, worse on 4 of 6 tracers.
Since the MCMC is the more faithful estimator by construction -- DESI publish a
Gaussian fit to a MARGINAL posterior, which chains estimate and a Fisher cannot
-- the 1.080 is not a better answer, it is a flattering one. Quote 1.325
(~49% equivalent uniform sigma error).

The same logic does not rescue the Fisher anywhere else: on DESI's own
covariance the MCMC moves 0.510 -> 0.308, i.e. the better estimator also gives
the better score. The asymmetry is the diagnostic. Our covariance is wrong in a
way whose error partially cancels against the Fisher's own approximation, so
using the Fisher hides it.

**Current standing, honest numbers:**

```
  DESI full syst bundle + its window, chains      0.308   (~21% equiv)
  thecov windowed + our window, chains            1.325   (~49% equiv)
  desilike no-window Gaussian, Fisher             1.448   (~51% equiv)
```

The first is the floor from everything that is neither covariance nor window.
The gap between it and the second -- 0.308 to 1.325 -- is what our covariance
construction still owes, and §130a says most of it is orientation, not scale.

### §130e — correction to §130a: sigma dominates D_J, not orientation

§130a concluded "the residual is now dominated by the shape of the 4-D
ellipsoid, not its size" and later entries repeated it. **Wrong.** It was an
inference, not a measurement, and the measurement says the opposite.

Decomposing D_J by substituting one half of the 4x4 from DESI (MCMC, dr1_map):

```
  method                 full D_J   sigma only   rho only
                                    (our sigma,  (DESI sigma,
                                     DESI rho)    our rho)
  DESI full bundle          0.308        0.230       0.092
  thecov + our window       1.325        0.741       0.475
```

Sigma carries ~75% of the divergence for the bundle and ~61% for ours. The two
halves do not sum to the full value (0.230 + 0.092 = 0.322 vs 0.308) because
D_J is not additive -- there is cross-talk between a wrong scale and a wrong
orientation -- but the ordering is unambiguous.

**Where §130a went wrong.** It compared the equivalent uniform sigma error (21%)
against the measured `mean |sigma/DESI-1|` (14%) and attributed the excess to
rho. That does not follow: `mean |sigma/DESI-1|` is a mean of ABSOLUTE relative
deviations, and per-target sigma SCATTER -- some targets too large, some too
small -- costs much more in D_J than a uniform shift of the same mean magnitude.
The excess was mostly sigma scatter, not orientation.

The lesson generalises: do not infer a decomposition from a scalar equivalence.
§130a said so about the equivalence itself ("a reference point, not a
decomposition") and then did exactly that two sentences later.

**Consequence.** Effort on the sigmas is worth MORE than §130a implied, not
less. For thecov the sigma-only D_J alone (0.741) exceeds the entire DESI-bundle
divergence (0.308), so per-target sigma accuracy is the largest single lever on
the emulator's 4x4 -- and §128a's window fix, which was a sigma fix, was
therefore attacking the right thing.

### §130f — what D_J actually compares, and the unstated summarisation convention

The Jeffreys divergence is NOT restricted to Gaussians -- `D_J = int (p-q) ln(p/q)`
is defined for any two distributions sharing support. Only the closed form used
here is Gaussian-specific. The restriction in our case comes from the REFERENCE,
not the metric:

```
  B (reference)  DESI Appendix A 4x4 -- explicitly "the Gaussian approximation"
  A (ours)       Fisher 4x4 (a Gaussian by construction), or np.cov of our chains
```

We hold samples and could compute more than a second moment; DESI publish only
the summary, so a sample-level comparison is impossible. That is why §130b's
non-Gaussianity is a bound on what the comparison can establish rather than
something fixable.

### The convention is unstated, and it is worth ~2%

The paper says "the Gaussian approximation" without saying how it was built.
That is not idle: §2334 states their error bars are the **68.3% CL around the
mean** while their central values are the **MAP**, and for a skewed posterior a
CL half-width and a sample standard deviation are different numbers. Ours is
`np.cov`.

Measured on our own chains, half-width of the 68.3% CL divided by the sample std:

```
   qiso 0.9917   qap 1.0196   f_sigmar 1.0034   m 0.9717
   mean |deviation| 2.3%,  max 10.8% (BGS qap)
```

A uniform 2.3% sigma error is `D_J ~ 0.004`, about 1% of the 0.308 floor. So the
ambiguity is real, documented, and **not worth chasing** -- with one exception:
BGS `qap` at 10.8%, which is the prior-dominated case §127 already flags, so its
BGS numbers carry this on top of everything else.

Note the direction is systematic: `m` has CL half-width consistently BELOW the
sample std (0.947-0.991 on 6/6 tracers), which is the signature of the negative
skew and heavy tails §130b measured on that parameter.

## §131 — ELG2: the failure is sigma, not rho, and it is not the covariance amplitude

ELG2 is the worst tracer on three independent diagnostics -- worst sigma in
§128a (0.231), sign-wrong `rho(qiso,qap)` in §127, and worst D_J in §130c, where
it also degrades most under the MCMC (1.83 -> 2.49). Localising it.

### It is sigma, and its rho is the BEST of the six

Per-tracer D_J decomposition, thecov + our window, MCMC:

```
  tracer    full   sigma only   rho only     per-target sigma ratio to DESI
     BGS   1.584        0.386      0.798     qiso 1.09  qap 1.02  fsr 0.98  m 0.68
    LRG1   1.218        1.196      0.487     qiso 1.77  qap 1.45  fsr 1.24  m 1.19
    LRG2   0.768        0.588      0.505     qiso 1.37  qap 1.39  fsr 1.22  m 0.87
    LRG3   0.830        0.183      0.528     qiso 1.04  qap 1.01  fsr 0.98  m 0.75
    ELG2   2.493        1.611      0.243     qiso 0.75  qap 0.70  fsr 0.62  m 0.58
     QSO   1.054        0.480      0.291     qiso 1.01  qap 1.03  fsr 0.77  m 0.71
```

ELG2's rho-only term is the LOWEST of all six. Its problem is entirely scale,
and the direction is coherent: **all four sigmas 25-42% too TIGHT**, the only
tracer where all four move the same way.

Note LRG1 fails in the OPPOSITE direction (20-77% too loose), so this is not a
global calibration error. Sign tracks `<nP0>`: the dense LRGs (3.66-3.67) come
out too loose, ELG2 (0.593, shot-noise dominated) too tight.

### It is NOT the data-covariance amplitude

Median ratio of DESI's full-bundle data covariance to our windowed one, same
grid:

```
  tracer   nP0    DESI/ours    l=0 block   l=2 block
     BGS  2.22         3.26        17.58        2.58
    LRG1  3.66         1.65         4.54        1.47
    LRG2  3.67         3.45        35.55        1.56
    LRG3  2.58         4.03        63.33        1.43
    ELG2  0.59         3.39        52.88        2.44
```

ELG2 sits mid-pack at 3.39. **LRG3 is further off (4.03) and its sigmas are
fine** (1.04/1.01/0.98/0.75). So the data-covariance ratio does not predict the
sigma ratio at all -- which is §123's result again: the Schur marginalisation
over 7 nuisances absorbs most of a covariance change. Do not reason from these
ratios to forecast accuracy.

The failure therefore arises in the COMPRESSION, not in the covariance
amplitude.

### Leading candidate, untested: the theta-cut

DESI's products are `thetacut0.05` -- small-angle pairs removed to mitigate
fibre collisions. **Our thecov covariance models no theta-cut at all.** Fibre
collisions are worst for ELGs, and the cut removes small-scale (high-k) pairs,
which is where a Gaussian covariance is most shot-noise dominated -- exactly
ELG2's regime at `nP0 = 0.593`. That would make our covariance too tight at high
k for ELG2 specifically, and it is consistent with ELG2 and BGS having the
largest `l=2` inflation in DESI's covariance (2.44 and 2.58 vs 1.43-1.56).

**Tested and eliminated in §131a below** -- DESI ship both a `thetacut0.05` and a
non-cut covariance, so the cut's effect is measurable rather than arguable, and
it is 0.6%.

Two candidates NOT separated from it: REPT derivative structure at `z~1.3` with
ELG's low bias, and the `SN2` prior normalisation `fsat sigma_v^2 / nbar`, whose
`fsat` for ELGs is the least well determined of the six.

### §131a — the theta-cut is eliminated, and the deficit is broadband

§131's leading candidate was the `thetacut0.05` DESI apply and we do not model.

**Measured directly, because DESI ship both products.** Ratio of their
`thetacut0.05` covariance diagonal to their non-cut one, same grid:

```
   BGS 0.999   LRG1 0.997   LRG2 0.995   LRG3 0.994   ELG2 0.994
```

The theta-cut is worth **0.6% on ELG2**, against a 39% deficit. Eliminated.

<!-- Do NOT re-derive this from k-dependence. A theta-cut masks `xi` at small
TRANSVERSE separation, `xi_cut(s) = xi(s) W(s_perp)`, and a product in
configuration space is a CONVOLUTION in Fourier space with the broad,
slowly-decaying transform of a step function. Its imprint is spread over ALL k,
not confined to high k -- it is also transverse-only and applied at fixed ANGLE,
so it lands at a redshift-dependent comoving scale and mixes multipoles. An
earlier draft of this section argued "broadband, therefore not the theta-cut",
which has the implication backwards. -->

### Separately: the deficit is flat in k

Truncating `kmax` answers a different and still useful question -- is the
discrepancy concentrated at small scales? Both covariances are built ONCE on the
full grid and SLICED; the thecov kernels are only valid on the grid they were
built for (`validate_kernel_grid`), and slicing to a bin subset is exact. The
diagnostic is our-covariance sigma over DESI-covariance sigma at MATCHED `kmax`
-- comparing a truncated forecast against DESI's published `kmax=0.20` result
would inflate our sigma purely from using less data.

```
  ELG2      kmax  nbins    qiso     qap     fsr       m
           0.200     36   0.606   0.607   0.575   0.684
           0.150     26   0.618   0.597   0.565   0.687
           0.120     20   0.664   0.627   0.600   0.705
           0.100     16   0.633   0.628   0.608   0.717

  LRG3     0.200     36   0.826   0.878   0.797   0.882
           0.100     16   0.851   0.937   0.826   0.885
```

Dropping 20 of 36 bins moves ELG2's ratio ~4%. The deficit is flat in `k`, and
LRG3 shows the same behaviour at smaller amplitude -- so this is one broadband
offset across tracers, worst on ELG2, not an ELG-specific pathology.

### What broadband points to

A k-independent multiplicative deficit is normalisation-like, which redirects
attention to:

- the shot-noise / `nbar` normalisation for ELG2 specifically (`nP0 = 0.593`, the
  shot-noise-dominated regime, where the covariance is most sensitive to it);
- DESI's added systematic matrices, which ARE broadband -- though Table 7 puts
  imaging at ~0.2 sigma for ELG/QSO and <0.1 for BGS/LRG, and LRG3 shows the
  same effect at 0.83, so this cannot be the whole story;
- the FKP normalisation convention, which §46 already found was the source of a
  spurious "universal n-bar deficit".

The two candidates §131 could not separate from the theta-cut -- REPT derivative
structure at `z~1.3`, and the `SN2` prior's `fsat sigma_v^2 / nbar` -- survive
untested, and both are broadband, so neither is eliminated here.

<callout>
**Method note.** When a candidate systematic ships as two data products
differing only in that systematic, measure the difference directly. Inferring it
from a proxy -- here, k-dependence -- risks an argument whose premise silently
assumes the systematic's k-space signature.
</callout>

### §131c — ELG2's shot noise is NOT anomalous, but the universal offset weights it hardest

`--check shot`, ours vs DESI's `num_shotnoise/norm`:

```
   BGS 0.541   LRG1 0.534   LRG2 0.525   LRG3 0.547   ELG2 0.538   QSO 0.743
```

**ELG2 sits mid-band.** Five of six tracers agree to within 2% of each other on
a ratio of ~0.54, which is §46's known MESH-based FKP norm convention, not
physics and not ELG-specific. An ELG-specific shot-noise error is dead.

### But a universal offset does not propagate uniformly

A Gaussian covariance goes as `(P + 1/nbar)^2`. With `nP0 = nbar*P` and a
shot-noise ratio `r`,

```
    cov_ours/cov_DESI = [ (1 + r/nP0) / (1 + 1/nP0) ]^2
```

so the SAME `r` costs a shot-noise-dominated tracer far more than a
cosmic-variance one. Predicted against measured (ours vs DESI's STAT-ONLY
covariance -- not the full bundle, so the systematic matrices cannot contaminate
the test):

```
  cov ratio = ours / DESI STAT-ONLY   (NOT the full bundle -- see below)
  r_shot    = Pshot_ours / Pshot_DESI, from --check shot
  pred/meas < 1 means shot noise OVER-predicts the deficit

  tracer    nP0   r_shot   predicted   measured   pred/meas
    LRG1   3.66    0.534       0.810      1.024        0.79
    LRG2   3.67    0.525       0.807      0.934        0.86
    LRG3   2.58    0.547       0.763      1.079        0.71
     BGS   2.22    0.541       0.735      0.747        0.98
    ELG2   0.59    0.538       0.504      0.704        0.72
     QSO   0.17    0.743       0.607      0.699        0.87
```

`r_shot` is read from the bundle's OBSERVABLE group (`num_shotnoise/norm`), which
is a property of the estimator and identical across bundle variants, so pairing
it with a stat-only covariance comparison is consistent.

The mechanism is real and points the right way: ELG2 has both the lowest
predicted ratio (0.504) and, with QSO, the lowest measured one (0.704, 0.699),
while the dense LRGs sit near 1. So the universal shot-noise offset IS part of
why ELG2 is worst -- via the `nP0` weighting, not via anything wrong with ELG2's
own shot noise.

**It is a contributor, not the explanation.** Every `pred/meas` is below 1, i.e.
shot noise OVER-predicts the deficit by 2-29%, with no clean structure and LRG3
badly wrong (predicted 0.763, actually 1.079). Something else offsets it.

### Incidental, and useful

Against DESI's **stat-only** covariance our windowed Gaussian sits at 0.70-1.08
across all six -- far closer than the 1.65-4.03 spread against the full bundle
in §131. Most of that earlier spread was DESI's added systematic matrices, not a
failure of our construction. Use stat-only for any test of the covariance
construction itself; use the full bundle only when comparing to DESI's published
constraints.

### §131d — the window matrix is VALIDATED against DESI's, to 2%

§128 promised this check and did not run it. The window built in
`window_matrix.py` had only internal checks -- normalisation, sane output
amplitude, reproducibility -- none of which can catch a window that is
self-consistently wrong.

**The test uses the rotation invariance of §127b.** `F = D^T C^-1 D` is
invariant under `D -> MD, C -> MCM^T`, so two SELF-CONSISTENT configurations
built on the same underlying covariance must agree if their windows describe the
same geometry:

```
   A   our (unrotated) window   +  DESI stat-only covariance, UNROTATED
   B   DESI's rotated window    +  DESI stat-only covariance, ROTATED
```

Everything except the window is DESI's, so any disagreement is ours. Both
stat-only products ship, rotated and not, which is what makes this possible.

```
   LRG2   qiso 0.981   qap 1.013   fsr 1.051   m 0.995
   ELG2   qiso 0.970   qap 0.976   fsr 1.022   m 0.992

                    mean |A/B-1|   mean |drho|   D_J(A,B)   equiv sigma
            LRG2            2.2%        0.0218     0.0099          3.6%
            ELG2            2.1%        0.0101     0.0167          4.7%
```

**Our window reproduces DESI's to 2% on the sigmas and 0.01-0.02 on the rho**,
worst single target 5.1% (LRG2 `f_sigmar`). The construction is correct, not
merely internally consistent.

`D_J(A,B) = 0.010-0.017` is the number to quote, because the sigma column alone
misses orientation -- §130e's mistake -- and because it is directly comparable
to the scale everything else is measured on: **0.308 for the best method against
DESI**. The two windows therefore differ by 3-5% of the residual being chased,
20-30x smaller than it. Note also that a sigma-level agreement is FLATTERING by
construction: §122 measured the Fisher compression as roughly twice as forgiving
as the covariance, so 2% on sigma admits a larger element-wise window
difference. An element-wise comparison is blocked by the rotation, so `D_J` is
the tightest bound available.

### And it eliminates the window as ELG2's problem

ELG2 agrees as well as LRG2 (2.1% vs 2.2%). Whatever makes ELG2 the worst
tracer, it is not the window. Running total for ELG2:

```
   theta-cut                        eliminated, 0.6%        §131a
   ELG2-specific shot noise         eliminated, mid-band    §131c
   the window MATRIX (derivatives)  eliminated, D_J 0.017   §131d
   universal shot-noise offset      CONTRIBUTOR via nP0     §131c
                                    (predicts 0.504, is 0.704)
   the window INSIDE the covariance NOT eliminated          <- still open
   remainder                        unexplained, in the covariance
```

<callout icon="⚠️" color="yellow_bg">
	**"The window" is two objects and only one is cleared.** The window MATRIX is
	the first-moment operator `<P_hat> = W P_theory` applied to the derivatives --
	that is what this section validates. The window inside thecov's COVARIANCE is
	the second-moment object: the survey-geometry kernels that give the covariance
	its bin-to-bin correlation structure. §131d's test held DESI's covariance fixed
	on BOTH sides, so the covariance-side window was never exercised by it.

	That one is only loosely validated -- §108/§109 got 3-14% against DESI's
	bin-bin correlation, an order of magnitude looser than the 2% here, and
	measured on correlation structure rather than amplitude. It sits exactly where
	the ELG2 residual is, and §122 found the kernels' frame-fixing residual tracks
	`w_FKP` dispersion with ELG2 among the two worst tracers at 13.7%. Do not read
	§131d as clearing it.
</callout>

The deficit is in the covariance construction itself, not in how it is applied
to the derivatives.

### §131e — the covariance-side window is fine too: ELG2's structure is right, its AMPLITUDE is low

§131d cleared the window MATRIX and explicitly left the window inside the
covariance open. Measuring it, against DESI STAT-ONLY so the systematic matrices
cannot contaminate:

```
  tracer    nP0 |  nn corr l=0            |  diag ratio ours/DESI, by k
                |  ours   DESI    o/D     |  low-k     mid   high-k   hi/lo
    LRG1   3.66 | 0.484  0.508   0.95     |  1.068   0.936    0.912    0.85
    LRG2   3.67 | 0.486  0.503   0.97     |  0.967   0.870    0.836    0.86
    LRG3   2.58 | 0.418  0.434   0.96     |  1.227   1.020    0.915    0.75
     BGS   2.22 | 0.406  0.477   0.85     |  0.664   0.681    0.772    1.16
    ELG2   0.59 | 0.334  0.345   0.97     |  0.748   0.701    0.671    0.90
     QSO   0.17 | 0.169  0.188   0.90     |  0.658   0.697    0.702    1.07
```

**ELG2's window correlation structure is the joint best of the six** -- 0.97 of
DESI's nearest-neighbour correlation, tied with LRG2 and well ahead of BGS
(0.85) and QSO (0.90). Its amplitude is 25-33% low and roughly flat in k
(hi/lo 0.90).

So the covariance-side window is **not** ELG2's problem either. The window puts
the right correlation between neighbouring bins; the covariance it correlates is
simply too small. Structure right, amplitude wrong -- a clean separation.

That closes every window-related suspect:

```
   window MATRIX (first moment)     eliminated, D_J 0.017     §131d
   window in the COVARIANCE         eliminated, nn 0.97       §131e
```

### What is left is amplitude, and it is over-explained

Covariance amplitude is set by `(P + 1/nbar)^2`. §131c showed the universal
shot-noise offset predicts ELG2 at 0.504 where it measures 0.704 -- shot noise
alone OVER-explains the deficit by ~40%, so something pushes back up. With the
window now eliminated as the source of that push, the remaining candidates are
the theory `P` amplitude at `z~1.3` and the interaction between the two terms
that the toy `(P + 1/nbar)^2` scaling does not capture.

**Incidental and worth chasing separately: BGS.** It has the WORST window
correlation of the six (0.85) yet its compressed sigmas are among the better
ones. That is the reverse of ELG2 and suggests the compression is forgiving of
correlation-structure error while unforgiving of amplitude error -- consistent
with §122's finding that the Fisher compression is about twice as forgiving as
the covariance, and a reason not to use nearest-neighbour correlation as the
primary validation of a covariance destined for compression.

## §132 — the windowed covariance's amplitude agreement is TWO LARGE ERRORS CANCELLING

§108/§109 validated the windowed construction on nearest-neighbour CORRELATION
(3-14%). §131e showed the Fisher compression is forgiving of structure error and
unforgiving of amplitude error, so that was the wrong axis. Doing amplitude.

A Gaussian covariance goes as `(P + Pshot)^2`, and our `Pshot` is a known ~0.54x
of DESI's (§46 norm convention, §131c). Correcting our diagonal per k with the
actual scale-dependent `P0`,

```
    c(k) = [ (P0(k) + Pshot_DESI) / (P0(k) + Pshot_ours) ]^2
```

removes that confound exactly rather than through §131c's `nP0` toy formula.
What remains is the window's amplitude contribution plus any `P` difference:

```
  tracer   raw ratio   shot-corrected   low-k   high-k
             (§131e)   <- window+P only
    LRG1       0.952            1.237   1.185    1.342
    LRG2       0.881            1.168   1.081    1.269
    LRG3       1.039            1.499   1.433    1.554
     BGS       0.708            0.929   0.762    1.234
    ELG2       0.695            1.521   1.183    1.754
     QSO       0.681            1.131   0.969    1.209
```

**Our windowed covariance is 13-52% TOO LARGE once shot noise is accounted for,
not too small.** The raw agreement of 0.68-1.04 is two large errors partially
cancelling:

```
   shot noise   0.54x   pulls the covariance DOWN
   window + P   1.13-1.52x   pushes it UP
   net          0.68-1.04
```

Structurally the same trap as §130's finding that the unwindowed Gaussian beats
old production, and as §130c's finding that the Fisher flatters our covariance.
Three separate cancellations now, all of which made a broken thing look better
than it is.

### ELG2 again

ELG2 has the largest over-boost (1.521) AND is the most shot-noise dominated
(`nP0 = 0.593`), so it has the most cancellation to do and the residual after it
is worst. That is why it is the worst tracer -- not one defect but the two
largest ones landing on the same sample.

The over-boost also GROWS with k, most steeply for ELG2 (1.183 -> 1.754). §131a
found the compressed sigma deficit is flat in k; that is the compression damping
a k-dependent covariance error, not evidence the error is k-independent.

### Caveats on these numbers

- The correction assumes our `P0` matches DESI's measured `P0`. Any amplitude
  difference in the theory contaminates it, and is not separated here.
- `flattheory` is the UNCONVOLVED theory while the covariance is of the
  CONVOLVED estimator, so `P0` in `c(k)` is slightly misstated -- worst at low k
  where the window suppresses most. Indicative, not precise.
- Both caveats affect the level, not the ordering or the sign of the conclusion.

### What this changes

§108/§109's validation should not be cited as establishing the windowed
covariance. It measured the one axis the compression ignores, and the amplitude
agreement it appeared to confirm is accidental. The construction needs
revalidating on amplitude with shot noise held fixed -- which is what this
section starts, and what the remaining `P0` caveats above would need to close.

### §132a — two different "P0", and it biased §131c

`P0` names two unrelated objects in this codebase, and §131c conflated them.

```
  FKP PIVOT P0     one scalar per tracer, DESI 2024 II Eq. (8.4), back-solved
                   from their weights (fkp_analytic_cov.fkp_p0_for). Used ONLY
                   in w_FKP = 1/(1 + n P0). BGS 7000, LRG 10000, ELG 4000,
                   QSO 6000.
  MONOPOLE P0(k)   the theory power spectrum monopole, a FUNCTION of k. What
                   enters a Gaussian covariance as (P + Pshot)^2.
```

They are far apart, and the gap is k-dependent:

```
  tracer   pivot   P0(k=0.02)   median   P0(k=0.20)   P0/pivot low -> high
    LRG1   10000        63230    14380         7681       6.32 -> 0.77
    LRG2   10000        61797    13921         7243       6.18 -> 0.72
    LRG3   10000        71949    16167         8254       7.19 -> 0.83
     BGS    7000        51348    11611         6302       7.34 -> 0.90
    ELG2    4000        20221     4296         2014       5.06 -> 0.50
```

The pivot sits near the monopole at HIGH k (0.72-0.90) and is **5-7x too small
at low k**. So `<nP0>` -- as printed by the randoms loader and used throughout
§131 -- characterises a tracer near `k ~ 0.2`, not across the fit range.

**This biased §131c.** Its prediction
`[(1 + r/nP0)/(1 + 1/nP0)]^2` wants `n * P(k)`, but was fed `n * P0_pivot`.
Understating `P` overstates shot-noise domination, which overstates the
predicted deficit -- exactly the direction of its failure (predicted 0.504,
measured 0.704, and every `pred/meas` below 1). §131c's mechanism is real; its
NUMBERS should not be quoted.

**§132 supersedes it**: the per-k correction there uses the actual monopole and
so does not carry this bias. That is why the two sections disagree about whether
our covariance is too small (§131c) or too large (§132) -- §132 is right.

### Scope: the PIPELINE is correct, only the diagnostic was wrong

Checked, because "we passed the pivot instead of the theory" would be a
production bug rather than a bookkeeping one. It is not:

```python
  shapefit/core.py:959     windowed_gaussian_cov(tracer_bin,
                               np.asarray(_theory_ext.power), ...)
  bao/windowed_cov.py:136  _load_randoms(..., fac.fkp_p0_for(tracer_bin), ...)
```

thecov receives `_theory_ext.power` -- the theory calculator's P0/P2/P4 on the
kernel grid, i.e. the actual scale-dependent monopole. The pivot enters only
through `_load_randoms`, where it builds `w_FKP = 1/(1 + n P0)`, which is
exactly where Eq. (8.4) says it belongs. Same in `_shotnoise_ratio`.

So the covariance construction has always used the right `P`. The conflation was
confined to §131c's hand-written diagnostic formula, and its consequence is that
§131c's numbers are wrong -- not that anything shipped is.

<callout icon="⚠️" color="yellow_bg">
	When reading or writing `nP0` in this file, state which `P0`. The randoms
	loader prints `<nP0>` from the PIVOT; any covariance argument needs the
	MONOPOLE at the relevant k. The code gets this right; the prose has twice
	not.
</callout>

### §132b — the over-boost is an effective MODE-COUNT deficit, not P and not the window

§132 found our windowed covariance 13-52% too large once shot noise is divided
out. A Gaussian covariance is `2(P + Pshot)^2 / N_modes`, so with `(P + Pshot)^2`
already corrected, only `P` itself, `N_modes`, or the window's boost can carry
it. Taking them in turn:

**P is correct.** `--check pk`, our theory against DESI's measured multipoles:

```
   LRG2   P0 ratio median 0.950, range [0.869, 1.028]
   ELG2   P0 ratio median 0.990, range [0.918, 1.176]
```

Ours is if anything slightly LOW at high k. A 15-25% amplitude excess -- what
would be needed -- is not there. (Ours is unconvolved and DESI's is convolved,
so exact agreement is not expected; a systematic excess of that size would still
show.) **Eliminated.**

**The window is not over-coupling.** §131e measured our nearest-neighbour
correlation at 0.85-0.97 of DESI's, i.e. slightly LESS coupled, which is the
wrong direction for an over-boost. **Argues against.**

**So it is `N_modes`.** With `(P + Pshot)^2` divided out, §132's 1.13-1.52 ratio
IS `N_desi / N_ours`: our covariance behaves as though the survey contains
13-52% FEWER independent modes than DESI's does. ELG2 is worst at 1.52 and it
grows with k (1.18 -> 1.75), so the deficit is scale-dependent, not a constant
volume factor.

### Where to look

`N_modes` is set by the survey volume and thecov's mode counting, both of which
have prior form in this file:

- §110: thecov's `math.sample_kmodes` returns a WRONG `Nmodes` for the FIRST bin
  of its enumeration (1.607x high for LRG1). `validate_kernel_grid` exists to
  keep that bin outside the fit range -- but that is a first-bin fix, and this
  deficit grows with k, so it is a different problem.
- §45a: an unresolved `V_eff/V_geom` anomaly, quarantined rather than closed.

The k-growth is the discriminating clue: a volume error is k-independent, so
whatever this is, it is in the mode counting or in the window kernels'
normalisation per bin, not in `V_survey`.

**This supersedes §131's framing of ELG2 as needing its own explanation.** Every
tracer carries the same mode-count deficit; ELG2 is worst because it has the
largest deficit AND the most shot-noise domination to cancel it against.

### §132c — a step at thecov's cube->shell transition, plus a baseline excess it cannot explain

`thecov/math.sample_kmodes` samples k-modes two ways: EXACT enumeration from a
cube below `k_shell_approx`, and a spherical-shell approximation above it with
`Nmodes = nmodes(boxsize**3, ...) = boxsize^3/3/(2 pi^2) (kmax^3 - kmin^3)`.
`geometry.py:782` passes **`k_shell_approx=0.1`**, which sits in the MIDDLE of
our 0.02-0.20 fit range. (Note the function's own default is 0.05; the call site
overrides it, and the assertion message on the next line hardcodes 0.1
separately.)

Shot-corrected diagonal ratio per k:

```
  LRG2   below k=0.1  1.094      above  1.222     step 1.118
  ELG2   below k=0.1  1.270      above  1.659     step 1.306
```

**There is a step at exactly the transition**, and it is bigger for ELG2. So the
shell approximation contributes 12-31% of the excess above k=0.1.

**But it is not the whole story.** Below k=0.1, where the mode count is EXACT
enumeration, our covariance is still 9% (LRG2) and 27% (ELG2) too large. Mode
counting cannot explain that region. ELG2 also climbs steadily below the
transition (1.14 at k=0.02 to 1.41 at k=0.09), so it has a second, smoother
k-dependence on top of the step.

So the 13-52% splits roughly into: a baseline excess present where the mode
count is exact, plus a step where the shell approximation takes over.

### Our installed thecov IS upstream main -- checked, byte-identical

The obvious worry was that `thecov 0.3.0` from the conda env lagged upstream,
which has commits through May 2026 including a "Fixed normalization bug"
(6363d91, Apr 2024). Diffed against `github.com/cosmodesi/thecov` main:

```
   base.py        0 changed lines (911)     IDENTICAL by md5
   covariance.py  0 changed lines (796)     IDENTICAL
   geometry.py    0 changed lines (1245)    IDENTICAL
   math.py        0 changed lines (302)     IDENTICAL
   utils.py       0 changed lines (76)      IDENTICAL
```

Upstream `setup.py` still declares `version='0.3.0'`, so the version string has
simply not moved while commits landed. **Every thecov-side conclusion in
§108-§132 rests on current source**, and the Apr 2024 normalization fix is
already in what we run.

So `k_shell_approx=0.1` and the shell approximation are current upstream
behaviour, not a stale copy. The step measured above is a live property of the
package.

Upstream ships a `thecov/tests/` directory that the installed package omits, but
it contains only `test_base.py` and **nothing referencing `nmodes`,
`sample_kmodes` or `k_shell`** -- so the mode counting has no upstream test
coverage, which is consistent with a discrepancy of this size going unnoticed.

### §132d — mode COUNTING is correct; the k=0.1 step must be mode SAMPLING

The proposed fix -- raise `k_shell_approx` above `kmax` so exact cube
enumeration covers the fit range -- rests on the shell approximation
under-counting modes. It does not.

`thecov.math.nmodes(V, k1, k2) = V (k2^3 - k1^3) / (6 pi^2)` is exactly the
continuum limit of the integer-lattice count. Counted directly against it:

```
   shell                exact lattice   thecov formula    ratio
   k=0.0525 +- .0025          338292         338498.4   0.9994
   k=0.1025 +- .0025         1292610        1289566.5   1.0024
   k=0.1525 +- .0025         2852352        2854226.9   0.9993
   k=0.1975 +- .0025         4781300        4787042.7   0.9988
```

**Accurate to 0.06-0.24%**, and it IMPROVES with k as the shells fill. Mode
counting is eliminated -- it cannot carry a 12-31% step, and raising
`k_shell_approx` would not fix one by that route.

### What the transition actually changes

`k_shell_approx` switches the mode SAMPLING, not the count:

```
   below   sample_from_cube    returns the ACTUAL lattice modes
   above   sample_from_shell   draws RANDOM directions on the shell
```

The window kernels are averages over those sampled modes. Random directions and
true lattice directions give different averages for anisotropic quantities --
which the multipole kernels are. So the step is plausibly a kernel-VALUE effect
from the sampling, not a normalisation effect from the count.

Raising `k_shell_approx` is therefore still a valid EXPERIMENT -- it swaps
random sampling for exact enumeration across the fit range -- but the motivation
has changed and so has the expected mechanism. It costs a full kernel
regeneration (1-8 h/tracer, Nmodes is divided into `WinKernel` at generation
time, §110), so it should not be run on the strength of a guess again.

### Correction to §132b

§132b's DESCRIPTION stands: our covariance behaves as though the survey has
13-52% fewer independent modes. Its ATTRIBUTION does not -- it pointed at
thecov's mode counting, which is now measured correct to 0.24%. The effective
deficit is real; the mode count is not its cause.

That is the second fix in this thread proposed from a wrong premise, after the
theta-cut/kmax test (§131a/§131b). Both times the premise was an assumed
mechanism that a cheap direct measurement refuted. Measure the mechanism before
proposing the fix.

### §132e — the "step at k_shell_approx" was an artifact of binning a smooth trend

§132c reported a step at thecov's cube->shell transition (LRG2 1.118x, ELG2
1.306x) by averaging the shot-corrected ratio either side of `k=0.1`. That was
binning a monotonic trend, which always produces a step wherever you cut it.

The bins actually straddling the transition:

```
   LRG2   k=0.0925  1.100  ->  k=0.1025  1.181     rise 0.081
   ELG2   k=0.0925  1.410  ->  k=0.1025  1.378     FALL 0.032
```

**ELG2 DECREASES across the switch.** There is no discontinuity. LRG2 drifts up
~0.02/bin throughout its range, and ELG2 climbs 1.14 -> 1.41 entirely BELOW the
transition, where sampling is exact lattice enumeration.

Two further arguments against `k_shell_approx`:

- `kmodes_sampled = 5000` per bin, and §122 measured the Monte-Carlo floor at
  0.7% on the diagonal. Random-direction sampling cannot produce a 12-31% BIAS
  at that sample size.
- At high k the lattice is nearly isotropic (millions of modes per shell), so
  random sampling should APPROXIMATE it well, not badly. The approximation is
  weakest at LOW k, which is where thecov correctly uses exact enumeration.

**`k_shell_approx` is not the culprit**, and the kernel regeneration §132d
priced at 1-8 h/tracer should not be spent on it.

### What the shot-corrected ratio actually looks like

A smooth monotonic rise in k, from ~1.1 to ~1.3 (LRG2) and ~1.14 to ~1.77
(ELG2), with no feature at any thecov branch point. Whatever inflates our
covariance does so progressively with k and much more steeply for the
shot-noise-dominated tracer -- which is a shape, not a normalisation, and rules
out anything applied per-bin as a constant.

Note this also weakens §132b's framing further: a k-dependent inflation is not
an "effective mode count deficit" in any clean sense, since a mode count is a
per-bin scalar. The description was convenient shorthand and should not be read
as a mechanism.

### Method note, third occurrence

§131a inferred the theta-cut from k-dependence; §132b/§132c inferred mode
counting from a binned step. Both were mechanisms assumed from a summary
statistic and refuted by a direct measurement costing minutes. When a candidate
is a specific line of code, read what that line does before building an argument
around it.

## §133 — the covariance gap is (P + Pshot)^2, not the geometry: settled

§132 chased a "13-52% over-boost" through mode counting (§132b), a step at
`k_shell_approx` (§132c), and a smooth k-rise with no branch-point feature
(§132e), eliminating each in turn and ending with no mechanism. This section
replaces the whole thread. Two structural mistakes ran through it:

1. It corrected the shot noise with a **toy formula** `[(P0+Sd)/(P0+So)]^2`
   rather than thecov's actual terms.
2. It used the **wrong `Pshot_ours`** in that formula.

Both are now fixed by measurement, and the answer changes sign and cause.

### The decomposition thecov already gives you

`_compute_covariance_survey` builds

```
   C = [ CV + (1+a) MIX + (1+a)^2 SHOT ] * (pk_renorm / I22)^2
```

and `get_pk` divides the supplied `P` by `pk_renorm`, so `pk_renorm = s` acts as

```
   C(s) = CV + s*MIX + s^2*SHOT
```

exactly -- the CV term is `s`-independent because `P` is physical, and the two
shot terms carry one and two powers. Calling the three `_get_*_term` methods
directly and reassembling reproduces the production covariance to **2.2e-16**,
so this is the covariance itself, not a model of it.

### §132's `Pshot_ours` was not the one in the covariance

§132 used `1/n_eff` from the forecast. thecov uses `(1+alpha) I12/I22`. They are
different objects and they differ by up to 24%:

```
  tracer   thecov (1+a)I12/I22   1/n_eff (§132)      DESI   thecov/DESI
    LRG1               3041.2           2715.1    5081.5        0.5985
    LRG2               3042.7           2748.0    5229.5        0.5818
    LRG3               5995.5           5236.9    9573.5        0.6263
     BGS               3261.1           3095.3    5723.1        0.5698
    ELG2               7139.3           5754.2   10692.0        0.6677
     QSO              37317.0          35208.0   47377.0        0.7877
```

The right-hand ratio is also **not** the uniform 0.54 §46/§131c quoted; it runs
0.57-0.79 and varies per tracer. **§132's 1.13-1.52 "over-boost" numbers should
not be quoted.**

### The deficit does not track the shot fraction, so it is not only shot noise

Over all 216 fit bins, with the shot fraction of our own covariance spanning a
factor of **425** (0.002 for BGS at k=0.02 to 0.839 for QSO at k=0.20):

```
   ours/DESI = 0.834 +- 0.165
   corr(ratio, shot fraction) = -0.543     slope -0.363
```

A pure shot-noise error of 0.6x would swing the ratio by a factor ~3 across that
span. It swings by 1.4. Shot noise is part of it, not all of it.

### What it IS: G = (P + Pshot)^2, with the geometry innocent

Write the Gaussian monopole variance as `C00 = 2 G / N_k`,
`N_k = V k^2 dk / (2 pi^2)`, `G = (P0+Ps)^2 + P2^2/5 + P4^2/9`, and invert for an
effective volume on each side. Then `C_ours/C_DESI = (G_ours/G_DESI) x
(V_DESI/V_ours)` by construction, and the question is which factor carries it:

```
  tracer   C ratio   G ratio   V ratio   product ||  Pshot only   P0 only
    LRG1     0.952     1.034     0.924     0.955  ||      0.783     1.251
    LRG2     0.881     0.858     1.036     0.888  ||      0.787     1.028
    LRG3     1.039     0.984     1.029     1.012  ||      0.710     1.364
     BGS     0.708     0.756     0.948     0.716  ||      0.743     0.962
    ELG2     0.695     0.592     1.140     0.675  ||      0.582     1.019
     QSO     0.681     0.650     1.045     0.680  ||      0.668     0.975
```

The product reproduces the measured ratio to 0.3-3% everywhere, and:

- **V ratio is 0.92-1.14.** The window kernels, the mode counting, the survey
  volume -- everything §132 spent four subsections on -- contribute at most 14%,
  and with no consistent sign.
- **G ratio carries the rest**, and splits into a shot-noise piece worth
  **0.58-0.79 on every tracer** and a `P0` piece worth 0.96-1.36 that is large
  only for LRG1 and LRG3.

**The inputs to the Gaussian formula are wrong; the geometry is right.** That is
the opposite of §132b's "effective mode-count deficit", which is now retired
rather than merely re-attributed.

### Where the shot noise goes wrong -- both pieces are §46, and both are geometry

`s = S_DESI/S_ours` factorises exactly into two known, independently computable
quantities:

```
  (a) NORM       gamma = I22 / A_DESI = 1.20-1.46
      thecov's I('22') = alpha sum_R NZ w_fkp^2 w is a PARTICLE sum -- it is
      §46's A_naive, confirmed here to 0.2% on all six. DESI normalises by the
      MESH quantity of Eq. (10.5). §47 reproduced that from the RANDOMS ALONE
      to 1.6%, NRAN-independent once self-pairs are removed.

  (b) NUMERATOR  1.06-1.36
      thecov: (1+alpha) I12 = (1+alpha) alpha sum_R w_fkp^2 w_comp -- ONE power
      of w_comp. DESI Eq. (10.6): sum_D w_tot^2 + alpha^2 sum_R w_tot^2 -- TWO.
      With sum_D f = alpha sum_R f the gap is sum_R w^2 w_fkp^2 / sum_R w w_fkp^2,
      i.e. the completeness-weight dispersion §46 measured at CV(w) = 0.31-0.61.
```

Measured: I22 matches A_naive to 0.2%, and the bundle norms recover §46's
A_DESI exactly (5.7022, 8.9003, 11.9881, 6.9746, 62.4599, 14.4095).

Both pieces are properties of the random catalogues and the mask. Under the
2026-08-11 amendment to the no-fudge rule -- selection function in, results out
-- this is on the same footing as the window kernels themselves. It is not a
covariance rescaling tuned to DESI's errors; it is thecov's own
`set_shotnoise`/`pk_renorm` hook, which exists precisely because the package
cannot know what normalisation the supplied `P` is on. `load_pypower` sets it
automatically (`pk_renorm = I('22')/pypower.wnorm`); we set theory multipoles
directly and so **never set it at all, leaving it at the default 1.**

### A note on the residual P0 term

The `P0 only` column is 1.25 (LRG1) and 1.36 (LRG3) -- our fiducial monopole
enters the covariance ~12-17% high for those two bins, which squares into the CV
term. That is our fiducial galaxy bias against DESI's fitted one, not a
covariance bug, and it is the one part of the gap that a shot-noise fix cannot
touch. It is also why LRG1/LRG3 currently look BEST (0.95, 1.04): a high `P0`
was cancelling a low `Pshot`. **A fourth cancellation**, after §130, §130c and
§132.

### §133a — the fix, and what it is worth

`pk_renorm` set to `s = S_DESI/S_ours`, everything else untouched, scored as the
windowed+convolved Fisher series against DESI's published 4x4:

```
  tracer      s  || sigma error %  (qiso, qap, fsr, m)     ||     D_J
                 ||         before        ->        after  || before  after
    LRG1   1.671 ||   6.9  7.0  6.3  6.2   19.0 16.4 13.5 10.1 ||  0.445  0.446
    LRG2   1.719 || -12.2 -9.5 -1.2 -13.5   -1.0 -0.3  6.2 -10.2 ||  0.882  0.640
    LRG3   1.597 || -24.1 -27.5 -12.8 -24.2 -13.0 -18.6 -4.8 -20.8 ||  1.443  0.919
     BGS   1.755 || -35.2 -3.3 -8.5 -37.6  -24.8  8.4  0.3 -34.2 ||  2.439  1.765
    ELG2   1.498 || -28.8 -35.6 -22.0 -5.9   -9.2 -20.1 -9.2  4.1 ||  1.915  0.909
     QSO   1.270 || -20.8 -19.0 -30.6 -7.8   -3.6 -2.4 -18.8  2.4 ||  1.164  0.559

  mean |sigma error|   16.9%  ->  11.3%
  mean D_J             1.381  ->   0.873
```

**ELG2 -- the tracer that started this whole thread -- halves, 1.915 -> 0.909.**
QSO more than halves. Five of six improve.

LRG1 is the exception and its regression is diagnostic, not a counterexample: it
is the tracer whose `P0 only` factor is 1.251, so its 22% shot-noise deficit was
being cancelled by a 25% `P0` excess. Removing one half of a cancellation makes
the number worse while making the pipeline more correct. This is the **fourth**
cancellation in this thread and the first one we broke deliberately.

### §133b — the correction is computable from the RANDOMS ALONE

Shipping `s` read off a DESI bundle would be a fudge factor by policy. It does
not have to be. Both pieces come from the random catalogues:

```
  A_mesh from randoms, Eq. (10.5) with the S47 self-pair subtraction:
    tracer   A_ran     A_DESI    ratio        s_randoms   s_true   ratio
      LRG1   5.8276    5.7022   1.0220           1.6906   1.6709   1.0118
      LRG2   9.0874    8.9003   1.0210           1.7383   1.7187   1.0114
      LRG3  12.2129   11.9881   1.0188           1.6626   1.5968   1.0412
       BGS   7.1937    6.9746   1.0314           1.9131   1.7549   1.0901
      ELG2  63.4289   62.4599   1.0155           1.5448   1.4976   1.0315
       QSO  14.6212   14.4095   1.0147           1.3522   1.2696   1.0651
```

**Norm to 1.5-3.1%, the full correction to 1.2-9.0%** (BGS worst, as it is in
§46's table too). And the numerator piece, predicted from the w_comp dispersion
alone, lands within 3.4-12.4% of the measured gap, with `CV(w) = 0.36-1.04`.

Shipped as `bao/windowed_cov._desi_shot_renorm`, on by default, with
`desi_shot_norm=False` retained so the A/B stays measurable. Production result,
end to end through `our_forecast`: **mean D_J 0.828, mean |sigma error| 11.0%**.

### 🔴 The N-scaling, got wrong once

The first cut put the explicit factor of `n_factor` in `I22` but not in
`A_mesh`, which made `s` exactly proportional to N (0.847 / 1.691 / 2.534 at
N = 0.5 / 1.0 / 1.5) -- a normalisation CONVENTION masquerading as a density
rescale, on top of the block rescale that already carries the density. Both
Eq. (10.5) and `I22` carry one power of the scaled density, so it belongs in
neither. After the fix `s` is N-stable at -0.1% to -2.4% for five tracers and
-10.7% for ELG2, the steepest n(z) -- the same ordering as §122's kernel
rescale, and the physical `w_fkp` dependence rather than a frozen constant.

Caught only because the N sweep was printed. **Print s(N), not s.**

### §133c — what is left, and what it is not

After the fix the covariance diagonal sits at 0.95-1.41 of DESI's, and the
residual is `P0`, not geometry:

```
  our theory / DESI measured     P0 median    P0 convolved    P2 convolved
    LRG1                             1.150           1.148           1.353
    LRG2                             1.012           1.010           1.242
    LRG3                             1.263           1.258           1.397
     BGS                             0.961           0.951           1.413
    ELG2                             1.033           1.030           1.048
     QSO                             0.906           0.911           1.188
```

Convolving through the §131d window matrix moves the median by **<1%**, so the
"ours is unconvolved, theirs is not" caveat that hedged §132b and §133e is worth
nothing at the median (it is worth 5-10% at the lowest two bins only). The gap
is real and it is in the theory: our fiducial monopole is 26% high for LRG3 and
15% high for LRG1, and our quadrupole is 5-41% high everywhere.

That is the HOD's `b1` and the RSD treatment against DESI's fitted values -- a
forecast INPUT, not a covariance defect. It is the correct next target, and it
is a different piece of the pipeline from anything §131-§133 touched.

### Sections this retires

- **§132b's "effective mode-count deficit"** -- withdrawn, not re-attributed.
  The effective volume ours/DESI is 0.92-1.14, mean 1.02, scatter 8%. There is
  no deficit to explain.
- **§132's 1.13-1.52 over-boost table** -- built on `1/n_eff`, which is not the
  shot noise in the covariance. Do not quote the numbers.
- **§131c's `nP0` prediction** -- already flagged in §132a; the mechanism it
  names is right and is now measured properly here.
- **§108/§109 as validation of the windowed covariance** -- §132 said they
  measured the wrong axis. The right axis now says the construction is sound,
  so they were right by luck; cite §133e for the amplitude instead.

### Method note, and it is the one that mattered

Three sections (§131a, §132b, §132c) proposed a mechanism from a summary
statistic and were refuted by a direct measurement costing minutes. What finally
worked was neither a better hypothesis nor a bigger computation: it was calling
thecov's own `_get_cosmic_variance_term` / `_get_mixed_term` /
`_get_shotnoise_term` and reassembling them, which reproduces the production
covariance to 2.2e-16 and turns every "is it X?" into arithmetic.

**The decomposition was available from the first day of §131.** Read what the
code computes before modelling what it computes.

### §133k — the P0/P2 excess is the THEORY, not our missing theta-cut

`build_window` applies no theta-cut while DESI's spectra are `thetacut0.05`
products whose window encodes that treatment, so the obvious reading of §133c
was that our forward model is missing it. Convolving the SAME theory through
DESI's OWN rotated window separates the two:

```
  tracer ||    OUR window    ||   DESI's window   ||  P2/P0 excess
         ||     P0       P2  ||     P0       P2   ||  ours   DESI
    LRG1 ||  1.148    1.353  ||  1.107    1.437   || 1.178  1.298
    LRG2 ||  1.010    1.242  ||  1.043    1.327   || 1.230  1.272
    LRG3 ||  1.258    1.397  ||  1.277    1.501   || 1.110  1.176
     BGS ||  0.951    1.413  ||  0.899    1.429   || 1.486  1.590
    ELG2 ||  1.030    1.048  ||  1.014    1.129   || 1.018  1.113
     QSO ||  0.911    1.188  ||  0.899    1.153   || 1.305  1.282
```

The excess **survives, and slightly grows**, under DESI's own window. So it is
not the theta-cut and not our window: the theory itself predicts a quadrupole
5-50% high and, for LRG1/LRG3, a monopole 15-26% high.

Note the two go in OPPOSITE directions for b1: P0 high wants b1 lower, P2/P0
high wants b1 higher (beta = f/b1). So it is not b1 alone -- the small-scale
damping is the other half, and that is the FoG/velocity-dispersion treatment,
not the covariance.

### §133l — the renormalisation costs nothing on the correlation axis

The shot terms are windowed too, so reweighting them moves the off-diagonal
structure §131e measured. It barely does:

```
  tracer   nn DESI   before/DESI   after/DESI
    LRG1    0.5473        0.9693       0.9579
    LRG2    0.5443        0.9822       0.9668
    LRG3    0.4745        0.9734       0.9457
     BGS    0.5126        0.8625       0.8586
    ELG2    0.3746        0.9663       0.9381
     QSO    0.1932        0.9006       0.8995
```

Worst case 2.8 percentage points (LRG3), against 0.55 gained in mean D_J. No
hidden cost.

### Closing the thread: the model is now predictive

`C_ours/C_DESI` after the fix, predicted as `(P0 part) x (V ratio)` from §133e
against the measured diagonal:

```
  tracer   predicted   measured
    LRG1       1.156      1.186
    LRG2       1.065      1.126
    LRG3       1.403      1.410
     BGS       0.912      0.946
    ELG2       1.162      1.168
     QSO       1.019      1.142   (QSO's P2 excess, not in the P0 part)
```

Everything that remains is the theory amplitude. **The covariance construction
is closed.**

## §134 — the residual is the EFT PRIOR CENTRE, not the HOD bias

§133 closed the covariance and left the fiducial theory as the leading term:
P0 15-26% high for LRG1/LRG3, P2 5-50% high on all six, surviving convolution
through DESI's own window. The obvious suspects were the HOD's `b1` and the
FoG treatment. Neither is it.

### §134a — the density fed to the HOD is NOT the cause

`b1 = HOD(nbar_comoving, z_eff)` with `nbar_comoving = N_tracers / V_shell`, one
sky-averaged number, while the randoms carry the real n(z) as NX. Those disagree
badly for the two widest bins:

```
  tracer   N/V (ours)      <NX>   int n^2/int n   ours/<NX>   ours/n_clus
    LRG1   3.6975e-04  3.8752e-04    4.0794e-04       0.954         0.906
    LRG2   3.6341e-04  3.8829e-04    4.0947e-04       0.936         0.887
    LRG3   1.9598e-04  2.7498e-04    3.3430e-04       0.713         0.586
     BGS   3.1897e-04  3.3923e-04    3.6157e-04       0.940         0.882
    ELG2   1.4464e-04  2.0019e-04    2.5588e-04       0.723         0.565
     QSO   2.7445e-05  2.7852e-05    2.8444e-05       0.985         0.965
```

LRG3 and ELG2 sit 28% below `<NX>` and 41% below the clustering-weighted
density. That looked like the answer. **It is not** -- b1 depends only
logarithmically on n̄, because abundance matching moves `M_cut` slowly:

```
  tracer     b1_NV   b1_zeff   b1_fkp    zeff/NV   fkp/NV
    LRG1     1.907     1.913    1.906      1.003    1.000
    LRG2     2.080     2.095    2.073      1.007    0.997
    LRG3     2.516     2.388    2.481      0.949    0.986
     BGS     1.516     1.513    1.515      0.998    0.999
    ELG2     1.440     1.374    1.398      0.954    0.971
     QSO     2.054     2.014    2.052      0.981    0.999
```

`b1_zeff` = HOD at NX(z_eff), which `build_shapefit_likelihood` ALREADY computes
for the V_eff -> n_eff inversion and then discards; `b1_fkp` = the FKP-weighted
effective bias over the slices. **A 28% density change moves b1 by 5%.** The
choice of density is worth at most that, against the 12% the P0 amplitude wants.
Eliminated.

### §134b — the excess is k^2-shaped, so it is not a bias error at all

A wrong `b1` rescales P by a constant. Fit the convolved ratio to
`r(k) = A (1 + a k^2)`:

```
  tracer ||  P0: A   a*kmax^2   r(0.02)  r(0.20) ||  P2: A   a*kmax^2   r(0.02)  r(0.20)
    LRG1 ||  0.998      0.468     0.992    1.459 ||  0.823      2.445     1.312    3.325
    LRG2 ||  0.915      0.358     0.876    1.224 ||  0.633      3.571     0.561    3.340
    LRG3 ||  1.158      0.275     1.035    1.454 ||  0.982      1.466     1.044    2.337
     BGS ||  0.810      0.581     0.732    1.305 ||  1.003      1.798     0.659    2.637
    ELG2 ||  1.008      0.064     1.101    1.099 ||  0.949      0.338     0.897    1.374
     QSO ||  0.832      0.338     0.941    1.174 ||  0.488      6.436     0.975    4.018
```

The k-independent part `A` is 0.81-1.16 -- **the bias is right to ~15%** -- and
essentially the whole excess is the k^2 term. For the quadrupole it is enormous:
QSO's P2 ratio runs 0.975 at k=0.02 to 4.018 at k=0.20.

### §134c — because every EFT nuisance is at exactly ZERO

```
  b1p     1.173      <- the only one we set
  b2p  bsp  b3p                        0.0    prior norm(0, 5)
  alpha0p alpha2p alpha4p alpha6p      0.0    prior norm(0, 12.5)
  sn0p                                 0.0    prior norm(0, 2)
  sn2p sn4p                            0.0    prior norm(0, 5)
```

Our fiducial spectrum is pure linear bias: no quadratic bias, no counterterms,
no stochastic term. That is a perfectly good PRIOR CENTRE and a poor SPECTRUM --
the counterterms are exactly what makes one-loop PT match data at k ~ 0.2, and
their absence is a k^2-growing excess concentrated in the quadrupole. Which is
what §134b measured.

Every one of those parameters enters the prediction LINEARLY at fixed `b1p`, so
one evaluation per parameter gives an exact design matrix and the MAP is a
linear solve with the prior rows appended. Fitting DESI's convolved P0 and P2,
weighted by DESI's own errors:

```
  tracer   chi2 (72 bins) ->   worst nuisance     convolved P0 hi-k   P2 hi-k
    LRG1   12318 ->  80        alpha0p +1.19s              1.000       0.965
    LRG2    7343 -> 104        alpha2p +1.87s              0.997       0.996
    LRG3   27276 ->  53        alpha2p -1.19s              1.000       1.009
     BGS    2777 ->  97        alpha0p +0.42s              0.993       1.023
    ELG2     329 ->  56        sn4p    -0.41s              1.002       1.006
     QSO    1248 ->  75        alpha2p +0.94s              0.999       1.101
```

**DESI's measured multipoles are reproduced by our theory, at our fiducial b1p,
with every nuisance inside 1.9 sigma of its own prior.** There is no bias bug
and no theory bug. The fiducial is simply the prior centre and the data is not.

### §134d — the HOD's sigma_v cannot supply the counterterm

`build_shapefit_likelihood` computes `sigma_v_sq_eff` from the HOD and
`sigma_fog` from it, and `theory_fiducial_params` then returns `{'b1p': ...}`
alone for REPT, discarding it. Since an EFT counterterm has units of Mpc^2/h^2
and is loosely ~sigma_v^2, the obvious first-principles route is to set the
counterterm fiducial from the quantity already in hand. It does not work:

```
  tracer   sigma_v [km/s]   sigma_fog [Mpc/h]   sigma_fog^2   /12.5 (alpha prior)
    LRG1            117.9               1.338          1.79                  0.14
    LRG2            109.0               1.240          1.54                  0.12
    LRG3             97.9               1.101          1.21                  0.10
     BGS            176.4               1.953          3.81                  0.31
    ELG2             55.5               0.599          0.36                  0.03
     QSO            600.1               6.340         40.20                  3.22
```

The data wants |alpha| ~ 0.3-1.9 sigma, i.e. 4-24 Mpc^2/h^2; the HOD's
sigma_fog^2 is 0.4-3.8. **An order of magnitude short.** The counterterm is a UV
response, not the satellite virial dispersion, and the satellite dispersion is
the only part the HOD knows about. (QSO's 40.2 is the 600 km/s redshift error,
a different effect, and QSO's fitted alpha0p is negative anyway.)

So there is no cheap first-principles fiducial for the counterterms sitting in
the codebase. Do not build this.

### §134e — and the cost is modest, ambiguous, and not worth a fix

Rebuilding ONLY the covariance at the MAP spectrum (derivatives, data vector and
marginalisation all left at the fiducial):

```
  tracer ||  sigma err %, prior centre    D_J ||  sigma err %, MAP      D_J
    LRG1 ||  19.3  16.6  13.7  10.2     0.448 ||  35.0  25.5  22.6  15.9   0.602
    LRG2 ||  -0.7  -0.1   6.4 -10.1     0.636 ||  17.0  12.6  19.2  -3.2   0.557
    LRG3 || -11.8 -17.6  -3.9 -20.4     0.877 ||   9.1  -2.2  14.5  -8.9   0.473
     BGS || -22.7  10.8   2.1 -33.5     1.668 || -12.7  20.1  13.6 -26.5   1.271
    ELG2 ||  -7.3 -18.6  -8.0   5.0     0.857 ||  -3.9 -16.1  -5.7   6.7   0.776
     QSO ||   1.7   2.7 -15.2   5.4     0.480 ||  16.8  16.9  -5.7  12.5   0.441

  mean |sigma err|   11.0%  ->  14.3%       mean D_J   0.828  ->  0.687
```

**D_J improves, sigma gets worse.** The MAP covariance is larger (G is 1.08-1.54x
the fiducial's), which pushes sigma up and away from DESI while improving the
orientation. That is not a clean win, and it does not point at a change to make.

It is also not a precise number. The MAP is fitted to the CONVOLVED spectrum,
and the constant/stochastic direction is nearly degenerate with the window --
the recovered UNCONVOLVED P0 runs 1.11-1.39x the fiducial (QSO 2.19x, 3.23x at
high k, which is not credible). **Treat §134e as indicative and QSO's row as
unusable.**

### Where this leaves the forecast

The fiducial-at-prior-centre choice is defensible: it is where DESI centres
those parameters too, they are floated and marginalised, and no first-principles
alternative exists (§134d). It costs the covariance ~0.14 in mean D_J with the
sign of the sigma error flipping, which is smaller than the 0.55 §133 recovered
and smaller than the 0.52 still separating us from DESI's own covariance.

**So the theory amplitude is understood but not worth fixing, and it is not the
next lever.** The remaining gap to DESI's 0.308 is orientation -- mean |drho|
0.1288 against DESI's 0.1228 -- which is where §94/§95 already put projection
effects.

### 🔴 Two errors in this section's own measurements

1. **The design matrix was corrupted.** `obs(**{**fid, {p: 1.0}})` leaves every
   PREVIOUSLY set nuisance at its last value, so column j came out as the
   cumulative sum of columns 1..j -- visible as b3p/alpha0p/alpha2p/alpha4p all
   returning ~18700 for LRG2. The corruption is triangular and nonsingular, so
   the column SPACE and the unregularised chi2 were unaffected, but every
   per-parameter value and the whole PRIORED fit were meaningless. Set every
   parameter explicitly on every call.
2. **A covariance was built on the unregularised fit** before checking the
   spectrum, and returned sigma errors of 10^4%. The unregularised solution runs
   along the EFT degeneracy (bsp -6.9 sigma, alpha0p +7.1 sigma) and is fine on
   the 36 fit bins and nonsense off them. **Print the substituted spectrum
   before building anything on it** -- one look at "P0 MAP/fid = 6.7" would have
   caught it before the forecast run, not after.

## §135 — 🔴 the chains never sampled the windowed covariance, and never have

§133 changed the windowed covariance by up to 41% on the diagonal, so the
thecov chains were rerun. They came back with **stored Fisher blocks identical
to the previous run, to three decimals, on all six tracers**:

```
  tracer   Fisher D_J old   new     change
    BGS             1.295  1.295     -0.00
   LRG1             1.320  1.320     -0.00
   LRG2             0.774  0.774     +0.00
   LRG3             0.574  0.574     +0.00
   ELG2             1.834  1.834     +0.00
    QSO             0.687  0.687     +0.00
```

A covariance change cannot leave a Fisher matrix untouched. The covariance was
not there.

### What the likelihood actually contains

`mcmc.build()` calls `sf_core.build_shapefit_likelihood(...)` and **never passes
`windowed_cov=`**, whose default is `False`. Measured on LRG2 at dr1_map:

```
  diag(MCMC likelihood) / diag(thecov windowed)     3.3434
  diag(MCMC likelihood) / diag(desilike unwindowed) 1.0279   <- the 2.8% is
                                                                fiducial vs dr1_map
  cov_components present:  C_gauss, C_SSC, C_total  <- SSC, which the windowed
                                                       path drops (§112)
```

**Every chain ever written -- `run_s117`, `run_ours_win`, `run_s123_bundle`, and
the rerun -- sampled desilike's unwindowed `ObservablesCovarianceMatrix`,
Gaussian + SSC.** `--window` convolves the DERIVATIVES only; there was no way to
ask for the windowed COVARIANCE at all, and `build()`'s own docstring asserted
the opposite ("a likelihood whose covariance is windowed and whose theory is
not"). That claim has been false since §108 introduced the windowed
construction.

### What this retracts

- **§130d's "thecov's honest score is 1.325"** — not thecov's covariance. The
  number is real but it describes desilike's unwindowed Gaussian+SSC with our
  window on the derivatives, which is not a series anyone meant to run.
- **The `windowed_conv` MCMC row** in every `score` table and the blue diamonds
  in every forecast plot, for the same reason. The Fisher row is unaffected --
  `_cov_series_targets` builds it through `our_forecast(windowed=True)`, which
  does set the flag.
- **§128a's chain-side claims** in so far as they compare covariances; its
  derivative-side result (30.6% vs 16.9% on sigma) is Fisher and stands.

`bundle_full` is **not** affected: `--desi-cov` passes `cov_override`, which
`build()` does forward, so DESI's covariance genuinely reached those chains and
its MCMC D_J of 0.308 stands.

### The fix

`windowed_cov=` threaded through `build()` and `sweep()`, `--windowed-cov` on
the CLI, `WINDOWED_COV=` in `run_mcmc_sweep.sh`. Default OFF, so every pre-§135
chain stays reproducible. Ignored when `cov_override` is given, since the
override IS the covariance. Verified:

```
  windowed_cov=False : diag / thecov-windowed = 3.3434
  windowed_cov=True  : diag / thecov-windowed = 1.0342   <- cosmology only
  components         : C_gauss, C_total       (SSC correctly dropped)
```

### Method note

This is the same failure as §133's: a capability that the prose described, that
the flag name implied, and that no measurement had ever confirmed. It survived
§108-§134 because every check compared chains to OTHER chains, where the missing
window cancels. **The thing that caught it was a null result** -- two runs that
should have differed and didn't. Diff the artefact, not just the answer.

<callout icon="⚠️" color="yellow_bg">
	A rerun that reproduces the previous numbers exactly is EVIDENCE, not
	reassurance. Check that the input you changed actually reached the code.
</callout>


## §138 — `forecast` renamed to `sigma`, subcommand and output stem

rho is a forecast too, so `forecast` named the whole family after one of its
members. It became visible once `plot_rho` gained the same `--relative` option
the sigma plot had.

```
  subcommand    comparison_plots.py forecast   ->  comparison_plots.py sigma
  output stem   shapefit_forecast_comparison_dr1*  ->  shapefit_sigma_comparison_dr1*
```

No alias: `forecast` now errors with the valid choices listed, which is clearer
than a silent redirect. Documented in `--help`, the module docstring (which also
gained the `score` and `all` subcommands, previously listed nowhere) and
`shapefit/README.md`.

**Older entries in this file were updated in place** so their filenames still
resolve, and the 14 existing PNGs were renamed to match. The prose of §75's
"`sigma` folded into `forecast`" is left as written -- it records what happened
at the time, and this section is the later half of that story.

`bao/comparison_plots.py` keeps its own `forecast` subcommand: bao/ is
regression-frozen and its plot is a different object (sigma of DH/DM/DV, no rho
counterpart), so the ambiguity this fixes does not arise there.

## §139 — the chains land, and the estimator moves the two covariances OPPOSITE ways

First sweep whose covariance is verifiably thecov's (§135a stamp: all 24 JSONs
carry `"cov": "thecov-windowed"`, components `C_gauss, C_total`, no `C_SSC`).
The §135 null test passes -- the stored Fisher blocks now differ from
`run_ours_win` on all six tracers, ratios 0.79-1.28.

```
  method                                    est      |sigma|   |drho|     D_J
  desilike no-window Gaussian            Fisher        0.188   0.1363   1.448
  thecov windowed cov [no window deriv]  Fisher        0.212   0.1370   1.572
  thecov windowed cov + our window       Fisher        0.110   0.1288   0.828
  thecov windowed cov + our window         MCMC        0.153   0.1366   1.201
  DESI full syst bundle + its window     Fisher        0.140   0.1228   0.478
  DESI full syst bundle + its window       MCMC        0.141   0.0768   0.308
```

**Marginalising helps DESI's covariance and hurts ours.**

```
  shift (MCMC - Fisher), per tracer
  ours     BGS +1.206  LRG1 +0.269  LRG2 +0.388  LRG3 +0.589  ELG2 +0.673  QSO +0.340
  DESI's   BGS -0.414  LRG1 +0.027  LRG2 -0.149  LRG3 -0.142  ELG2 -0.294  QSO +0.102
```

Ours is positive on **6/6** at 1.2-2.8x the per-seed rms -- sign alone gives
p ~ 1.6%. DESI's is negative on 4/6. Mean shift +0.578 against -0.145. (Not
"opposite on every tracer": LRG1 and QSO drift up for DESI too.)

That is the wrong direction for us. DESI's published 4x4 IS an MCMC result, so
replacing our Fisher with an actual marginal posterior should move us TOWARD it.
For their covariance it does. For ours it moves away.

### It is not under-convergence inflating the recovered 4x4

```
  sigma_MCMC / sigma_Fisher     qiso     qap     fsr       m     all
  ours (thecov)                1.097   1.008   0.890   0.744   0.935
  DESI bundle                  1.110   1.047   0.949   0.919   1.006
```

Ours come out SMALLER, not larger. And the effect is confined to the two
ShapeFit directions: `qiso`/`qap` behave the same under both covariances, while
marginalising shrinks our `sigma(m)` by 26% and `sigma(f_sigma_r)` by 11%,
against DESI's 8% and 5%. Meanwhile `mean|drho|` goes 0.1330 -> 0.1366 for us
(away) and 0.1237 -> 0.0768 for them (toward).

### Leading hypothesis: the covariance's OFF-DIAGONAL structure

§133 fixed the amplitude and did not touch the bin-bin correlations. §131e
measured our nearest-neighbour correlation at **0.86-0.97 of DESI's** -- our
bins are slightly LESS correlated. Less correlated bins carry more
effectively-independent information about broadband shape, and `m` is the
broadband-tilt parameter, so an under-coupled covariance should give a too-tight
`sigma(m)` on marginalisation while barely touching `qiso`/`qap`, which are set
by the BAO feature. That is exactly the pattern above.

The Fisher cannot see it: curvature at the peak does not care how the nuisance
directions integrate out; the marginal posterior does.

**This inverts §131e.** Its conclusion -- "the compression is forgiving of
structure error and unforgiving of amplitude error" -- was measured on the
Fisher and does not survive the chains. With the amplitude fixed by §133, the
off-diagonal structure is now the leading term.

### Caveats to attach to the 1.201

- **Our chains are 3-6x noisier seed-to-seed than DESI's** (D_J rms 0.14-0.61
  against 0.018-0.171). BGS alone spans 1.87-3.48 over four seeds and dominates
  the mean. Same sampler, same iterations, similar acceptance and tau -- so the
  instability is the posterior shape our covariance produces, which is itself
  consistent with the hypothesis above.
- **The summarisation convention is worth 15% here**, not §130f's ~2%: D_J of
  the seed-averaged parameters is 1.201, the mean of per-seed D_J is 1.383. The
  `score` table uses the former.
- Neither sweep reaches emcee's `niter > 50 tau` criterion (both sit at
  niter/tau ~ 10-12 at the 2000 ceiling). Equal for both series, so the
  comparison is fair, but neither is a converged posterior.

### §139a — the correlation deficit is real and much larger than §131e said, and it costs almost nothing

§131e's "0.85-0.97 of DESI's" is right for the NEAREST NEIGHBOUR and badly
understates the rest. Mean |R| per lag, ours/DESI, both unrotated on the same
grid:

```
  ours/DESI      lag1    lag2    lag3    lag4   l0xl2
    BGS         0.844   0.546   0.300   0.103   0.503
    LRG1        0.939   0.612   0.255   0.110   0.549
    LRG2        0.951   0.634   0.229   0.119   0.537
    LRG3        0.935   0.575   0.241   0.091   0.408
    ELG2        0.940   0.635   0.407   0.162   0.326
    QSO         0.899   0.458   0.185   0.079   0.125
```

Half of DESI's at lag 2, a quarter at lag 3, a TENTH at lag 4; the l0xl2 block
2-8x too weak. Our covariance is far closer to diagonal than DESI's.

**But it is worth 0.03.** Every covariance factorises as `C = sqrt(D) R sqrt(D)`,
so swapping D and R between ours and DESI's separates amplitude from structure
exactly:

```
  MEAN over 6 tracers        qiso    qap    fsr      m     D_J
    our D, our R             -3.6   -1.0   -0.8   -7.2   0.828
    our D, DESI R            -8.2   -6.0   -2.7   -9.7   0.799
    DESI D, our R           -10.3   -9.3   -6.8   -9.9   1.032
    DESI D, DESI R          -14.7  -13.9   -8.5  -12.2   1.019
```

Replacing our correlation matrix wholesale with DESI's moves D_J by **0.029**.
So §139's hypothesis fails its first test: off-diagonal structure is not the
leading term on the Fisher.

The `DESI D` rows being WORSE is the expected control, not a puzzle: the only
basis-matched DESI covariance is the stat-only unrotated product, which §46 puts
at 1.22-1.43x too small, so its diagonal drives every sigma negative. The R-swap
is unaffected -- a correlation matrix is amplitude-free by construction.

### §139b — `kmax_window` is not truncating the kernel

`kmax_window=0.02` sets `cellsize = pi/kmax_window`, so the window FFT's Nyquist
IS 0.02 = four bins at dk=0.005, which would explain a correlation dying at lag
4. It does not:

```
  LRG2  boxsize 7854  nmesh 50  delta_k_max 24 bins  knyquist 0.0200
        |kernel| vs lag  0:1.000 1:0.403 2:0.075 3:0.012 4:0.005 5:0.001 6:0.000
        last lag with any weight: 7  (dk 0.035)
```

Weight extends to lag 7, past the Nyquist, and the decay is smooth. That is a
narrow PHYSICAL window width, not a clipped one. Eliminated.

### §139c — what is missing is the SSC term §112 dropped

The right question was not "why does ours decay too fast" but "why does DESI's
not decay at all". Out to lag 8:

```
  ours/DESI      lag1        lag2        lag3        lag4        lag6        lag8
    BGS     0.403/0.477 0.107/0.196 0.034/0.114 0.010/0.094 0.000/0.092 0.000/0.076
    LRG1    0.477/0.508 0.105/0.171 0.027/0.106 0.011/0.103 0.000/0.095 0.000/0.091
    LRG2    0.478/0.503 0.105/0.166 0.023/0.101 0.011/0.092 0.000/0.086 0.000/0.084
    LRG3    0.405/0.434 0.067/0.116 0.019/0.079 0.006/0.070 0.000/0.064 0.000/0.062
    ELG2    0.324/0.345 0.043/0.067 0.015/0.037* 0.004/0.026* 0.000/0.026* 0.000/0.021*
    QSO     0.169/0.188 0.022/0.048* 0.009/0.049* 0.003/0.041* 0.000/0.037* 0.000/0.027*
                                    (* within 2x the N=1000 mock noise floor, 0.050)
```

**Ours reaches exactly 0.000 by lag 5. DESI's plateaus at 0.06-0.10 forever.** A
window gives a DECAYING kernel, which ours correctly has. A flat floor is a
rank-low broadband mode. §112 drops exactly such a term.

Adding it back reproduces the shape:

```
  MEAN               lag1    lag2    lag3    lag4    lag6    lag8     D_J
    gauss only      0.376   0.075   0.021   0.008   0.000   0.000   0.828
    gauss + SSC     0.439   0.176   0.130   0.119   0.112   0.111   0.825
    DESI            0.409   0.128   0.081   0.071   0.067   0.060   1.019
```

Right shape, ~1.9x too much at long lag on the dense tracers, about right on
LRG3 (0.077 vs 0.062), too LITTLE on ELG2/QSO (0.007 vs 0.021, 0.001 vs 0.027)
-- where DESI's floor is itself near the mock noise. The ordering follows the
cosmic-variance fraction, which is what SSC scales with.

**And D_J moves 0.828 -> 0.825.** §112 predicted this exactly: C_SSC is rank one
and broadband, so the Schur marginalisation absorbs it. Explaining the
correlation deficit and fixing the forecast turn out to be different problems.

### §139d — 🔴 §112's SSC weights do not reproduce

The externally computed `C_SSC` matches the pipeline's own to **2.6e-07**, so
the computation is right. The weights are not what §112 records:

```
  LRG1   SSC / unwindowed Gauss   0.0113   (§112: 0.093)
         SSC / windowed Gauss     0.0364   (§112: 0.357)
         unwindowed / windowed    3.323    (§112: 3.8 -- §133 explains this one)
```

The 3.8 -> 3.32 is §133's amplitude fix. The factor **8** on the SSC weight is
not, since §133 never touched the unwindowed path. **§112's premise for dropping
SSC -- "35.7% where DESI implies at most 6.8%, so ~5x too large" -- does not hold
today**: it is 3.6% against that same 6.8%. Whatever changed is not identified
here, and §112's decision should be re-derived rather than inherited.

### Where this leaves §139

The structure hypothesis is refuted, twice: the full R-swap is worth 0.029 and
its specific missing piece, SSC, is worth 0.003. The correlation deficit is now
UNDERSTOOD (missing rank-one broadband term) and shown NOT to be the cause of
the MCMC degradation. That remains unexplained.

## §140 — 🔴 the MCMC "degradation" is a SAMPLER ARTEFACT, not physics

§139 found the marginal posterior scoring WORSE against DESI than the Fisher
(0.805 -> 1.201) while DESI's own covariance improves (0.478 -> 0.308). A
posterior cannot be a worse estimator of a posterior. It is not.

### Eliminated first

- **Prior-boundary railing.** Fraction of post-burn samples within 1% of a hard
  bound: `qap` 1.00% on BGS, everything else < 0.15%, `qiso`/`dm`/`df`/`b1p`
  ~0.00% on all six. Not truncation.
- **Stuck or outlier walkers.** Per-walker mean `qiso` spread: max |z| = 1.84-2.29
  across all 24 chains, zero walkers beyond 3 sigma.
- **A prior mismatch between the two estimators.** `make_log_prob` adds `pr(xi)`
  for every parameter, so the chain samples a posterior; the question was
  whether desilike's Fisher carries the same prior curvature. It does: the
  Fisher's marginal `alpha2p`/`alpha4p` sigma is 0.99x the prior width (they are
  entirely prior-dominated, which is only possible if the prior is in there), and
  ADDING the curvature a second time double-counts -- D_J goes 1.560 -> 1.811 on
  BGS, 0.607 -> 0.710 on LRG2, with sigma(m) shrinking 9%. Same posterior, both
  sides.

### The chains are not converged, and that alone is worth ~0.3

Split-half D_J between the two halves of each post-burn chain: **0.076-0.397**.
And D_J vs DESI recomputed at increasing burn-in does not settle:

```
  tracer     JSON   burn40   burn50   burn60   burn75   burn85
    BGS     2.766    2.766    2.706    2.547    2.551    2.444
   LRG1     0.763    0.763    0.784    0.754    0.783    0.805
   LRG2     0.995    0.995    1.032    1.141    1.288    1.374
   LRG3     1.380    1.380    1.471    1.558    1.643    1.579
   ELG2     1.526    1.526    1.514    1.438    1.364    1.360
    QSO     0.867    0.867    0.877    0.946    1.056    1.176
```

10-40% drift, different directions per tracer. (The reconstruction is validated:
rebuilding each seed's 4x4 from the saved chain reproduces the JSON to 1.0000 and
rho to 5 decimals. `samples[:,2]` carries ABSOLUTE f_sigmar -- dividing by
`f_sigmar_fid` is required, and not doing so inflates D_J 5-10x.)

### 🔴 The anomaly: the sampler does not explore the linear nuisances

§134c established that `b2p, bsp, alpha0p, alpha2p, alpha4p, sn0p, sn2p, sn4p`
enter the prediction **linearly** at fixed `b1p`. For linear parameters in a
Gaussian likelihood the posterior is EXACTLY Gaussian and the Fisher is EXACT,
so chain sigma / Fisher sigma must be 1 up to sampling noise. It is not:

```
  chain sd / Fisher sd
  tracer    b2p    bsp  alpha0p alpha2p alpha4p  sn0p   sn2p   sn4p   mean
    BGS   0.207  0.108  0.714  0.671  0.675  0.482  0.609  0.872   0.542
   LRG1   0.170  0.087  0.803  0.686  0.729  0.568  0.543  0.791   0.547
   LRG2   0.138  0.075  0.812  0.724  0.720  0.546  0.634  0.878   0.566
    QSO   0.148  0.073  0.780  0.648  0.704  0.615  0.581  0.758   0.538
```

**The chain recovers ~55% of the correct nuisance width, and 8-21% for
`b2p`/`bsp`.** Under-exploring the nuisance subspace UNDER-marginalises the
targets, which is exactly the measured signature: sigma_MCMC/sigma_Fisher =
0.744 on `m` and 0.890 on `f_sigma_r` -- the two broadband directions the
nuisances soak up -- against 1.10 and 1.01 on `qiso`/`qap`, which they do not.

§134c also measured the column correlation among those parameters at **0.994**.
A near-degenerate 9-dimensional block is precisely where emcee's StretchMove
fails, and §118 wrote that down: its scale `z` has no `ndim` dependence and pays
for dimension through the `(ndim-1)log z` Jacobian, so in high dimension only
tiny steps survive.

### Three fixes were implemented and never used

```
  --windowed-cov   the covariance itself          never passed  -> §135
  --marg-linear    solves 6 of the linear nuisances analytically, EXACTLY
  --moves de       §118's DEMove, written as the fix for the above
```

`--marg-linear` measured on LRG2: 13 -> 7 sampled dimensions, acceptance
0.334 -> 0.438, 15% more wall per iteration. It is not an approximation -- the
parameters it removes are the ones whose posterior is exactly Gaussian.

**So the honest reading of §139 is that its central number is not a measurement
of the covariance.** 1.201 is what an under-converged sampler that cannot explore
a degenerate 9-dimensional nuisance block reports. The Fisher, which
marginalises those directions exactly, is the more trustworthy estimator here --
the reverse of the usual ordering, and only because the nuisances are linear.

### 🔴 §140 correction — §118 already found this, and already falsified my mechanism

§140 presented the nuisance under-sampling as a new anomaly. It is not. §118
records it directly:

> *"an under-explored chain reports widths that are too small, which is what
> `bsp` at 0.07 of its Fisher width and `dm` at 0.76 are showing"*

§140 measured `bsp` at 0.073-0.108 and `dm` is the target `m`, whose
sigma_MCMC/sigma_Fisher is 0.744. Same numbers, rediscovered.

**And §118 already tested the mechanisms §140 proposed**, at matched n, with the
32-walker chains as controls:

```
  config  walkers    n=150     n=300     n=450     acceptance
  plain      32     tau  8    tau 23    tau 37     0.359 / 0.322
  plain      64                         tau 35     0.315
  plain     128     tau  8                         0.357
  marg       32     tau  7    tau 22    tau 33     0.410
  marg       64               tau 21               0.421
  marg      128     tau  8                         0.427
```

tau within ~5% across 32/64/128 on both configs, acceptance flat. Together with
the §117 walker ball and the DEMove proposal that is **three hypotheses and
three negatives**, plus a check that the posterior is not a banana (skew <= 0.2,
excess kurtosis <= 0.47 in principal coordinates). §118's verdict stands: *"No
mechanism is identified."*

**This falsifies §140a's conditioning story as stated.** If the 22-60x stiffer
posterior mattered through finite-ensemble collapse along a stiff direction,
128 walkers would have helped. They did not. emcee's StretchMove is affine
invariant and §117 already starts the ensemble in the Fisher's shape, so the
condition number should not bite at all -- and the walker test says it does not.

### What §140 does add

1. **A differential.** §118 studied our covariance alone. §140 has the SAME
   sampler, parameters and priors producing Fisher->MCMC IMPROVEMENT on DESI's
   covariance (0.478 -> 0.308) and DEGRADATION on ours (0.805 -> 1.201). That
   comparison did not exist before.
2. **The decisive test it implies**, now running: the recovery ratio computed
   from chains that used DESI's covariance, same sampler configuration.
   - ~1.0 -> the under-sampling is covariance-specific and §140's claim survives.
   - ~0.5 -> it is universal, cannot explain the D_J difference, and §140's
     central claim must be withdrawn.

### The standing theme, now at four

```
  --windowed-cov   never passed until §135        the covariance itself
  --marg-linear    §118 called it production      never passed since
  --moves de       §118 wrote it as the fix       never passed
  --pool           implemented, correct           never passed; 24 of 64 cores idle
```

Every one implemented, documented, and unused. Reading §118 before writing §140
would have saved a day.

### 🔴 §140e — the decisive test WITHDRAWS §140's central claim

§140 argued the Fisher->MCMC asymmetry (ours degrades 0.805 -> 1.201, DESI's
improves 0.478 -> 0.308) is caused by the sampler failing to explore the
degenerate linear-nuisance block under OUR covariance specifically. The test was
stated in advance: recovery ratio (chain sigma / Fisher sigma) from chains run
with DESI's covariance. ~1.0 -> covariance-specific, claim survives. ~0.5 ->
universal, claim withdrawn.

Both runs at 600 iterations, seed 42, stretch, 32 walkers, 13 varied, dr1_map;
truncated to the SAME first n with the same 40% burn so length cannot confound:

```
  tracer   n     b2p    bsp  alpha0p alpha2p alpha4p  sn0p   sn2p   sn4p   MEAN
    BGS  200   0.247  0.170  0.740  0.577  0.662  0.674  0.635  0.880   0.573  A DESI
    BGS  200   0.137  0.067  0.583  0.714  0.692  0.402  0.626  0.796   0.502  B thecov
   LRG1  200   0.176  0.094  0.758  0.709  0.722  0.658  0.563  0.706   0.548  A DESI
   LRG1  200   0.082  0.037  0.622  0.722  0.579  0.392  0.652  0.811   0.487  B thecov
   LRG2  200   0.277  0.110  0.869  0.806  0.728  0.736  0.748  0.951   0.653  A DESI
   LRG2  200   0.093  0.050  0.680  0.666  0.798  0.453  0.655  0.808   0.525  B thecov
   LRG3  200   0.236  0.127  0.831  0.767  0.741  0.598  0.591  0.787   0.585  A DESI
   LRG3  200   0.061  0.030  0.740  0.698  0.834  0.523  0.576  0.678   0.517  B thecov
   ELG2  300   0.218  0.103  0.685  0.721  0.762  0.691  0.558  0.787   0.566  A DESI
   ELG2  300   0.072  0.039  0.610  0.595  0.639  0.457  0.536  0.784   0.466  B thecov
    QSO  300   0.275  0.123  0.861  0.697  0.672  0.922  0.782  0.838   0.646  A DESI
    QSO  300   0.096  0.046  0.773  0.677  0.703  0.582  0.687  0.766   0.541  B thecov

  A DESI   mean over tracers = 0.595
  B thecov mean over tracers = 0.507
```

**Neither is 1.0. The under-sampling is UNIVERSAL.** DESI's covariance recovers
0.595 against our 0.507 -- better by 17% relative, on every tracer and every
parameter, but nowhere near the factor of two that would be needed to explain a
Fisher->MCMC step going one way for them and the other for us.

**§140's central claim is withdrawn.** The nuisance under-sampling is real (and
was §118's, not §140's) but it is a property of this posterior under ANY
covariance, so it cannot be the discriminator. The Fisher->MCMC asymmetry
remains unexplained -- as does §118's long correlation time, now for the second
time.

### What this changes downstream

- **DESI's 0.308 is not a gold standard either.** It comes from chains whose
  recovery ratio is 0.595 -- the same instrument, barely less broken. Quoting it
  as "the floor" throughout §133-§139 overstated it; it is the best number we
  have, not a correct one.
- **The case for the Fisher gets STRONGER, not weaker.** If every chain in this
  pipeline under-marginalises by ~2x regardless of covariance, then no MCMC here
  measures what we want, while the Fisher is EXACT for the six linear nuisances
  and near-exact for the four targets (§118: skew <= 0.2, excess kurtosis
  <= 0.47). Use the Fisher for production labels; treat chains as spot-checks and
  stop reporting their D_J as a headline.
- The 17% relative gap between the two covariances is the one residual worth a
  note: DESI's posterior IS mildly easier to sample. Consistent with its 22-60x
  better conditioning (§140a), but far too small to carry the D_J asymmetry, so
  §140a stays retired.

### §141 — 🔴 `--pool` DEADLOCKS; and the fair DESI comparison

`run_emcee` has taken a `pool_size` since S108 and the sweep never passed it, so
24 jobs use 24 of 64 cores. Wiring `POOL=` into `run_mcmc_sweep.sh` and
launching at `POOL=2` produced 24 jobs that started cleanly --

```
  24  covariance: override  (components: C_SSC, C_analytic, C_gauss, C_total)
  24  analytic marginalisation: 6 linear nuisances solved
  24  varied: qiso, qap, dm, df, b1p, b2p, bsp
  24    emcee pool: 2 workers
```

-- and then **hung**. 78 processes alive, zero tracebacks, load average 1.44,
every job stopped at the line immediately before sampling. That is a
fork-after-threads deadlock: `multiprocessing.Pool` forks a parent that has
already initialised CLASS/cosmoprimo and their thread pools, and the child
inherits a lock held by a thread that does not exist in it. `OMP_NUM_THREADS=1`
does not prevent it.

**This is the worst of the four unused options.** `--windowed-cov`,
`--marg-linear` and `--moves de` did nothing when unused; `--pool` fails
silently, looks configured, and burns the run. It should either be fixed
(spawn/forkserver start method, or build the likelihood INSIDE each worker) or
removed. Until then do not pass it.

So the throughput problem is still open: 24 of 64 cores, and the one mechanism
for using the rest does not work.

### The fair comparison, now running

S140's `--marg-linear` result (thecov MCMC D_J 1.201 -> 0.265) was NOT
like-for-like: our chains used the analytic marginalisation and DESI's did not.
`mcmc_sweep_20260826_105342` runs DESI's full-syst bundle covariance with its
rotated window and `--marg-linear`, matching `mcmc_sweep_20260825_220120` in
every other respect -- 2000 iterations, seeds 42-45, stretch, 32 walkers, 7
varied, dr1_map. Until it lands, 0.265 vs 0.308 should not be quoted as ours
beating DESI's.

## §142 — `--marg-linear` measured: the sampler artefact is real and it is fixable

§140 diagnosed the chains as under-marginalising the linear EFT nuisances and
§140e withdrew the claim that this was specific to OUR covariance. What §140
never recorded is the outcome of actually turning the fix on.
`mcmc_sweep_20260825_220120`: thecov windowed covariance + our window, 2000
iterations, seeds 42-45, stretch, 32 walkers, `--marg-linear`, all 24 jobs
stamped `thecov-windowed` and `6 linear nuisances solved`, 7 varied.

```
  method                                  est    |sigma|   |drho|     D_J
  thecov windowed cov + our window     Fisher      0.110   0.1288   0.828
  thecov windowed cov + our window       MCMC      0.125   0.0768   0.265   <- was 1.201
  DESI full syst bundle + its window   Fisher      0.140   0.1228   0.478
  DESI full syst bundle + its window     MCMC      0.141   0.0768   0.308
```

**MCMC D_J 1.201 -> 0.265, and mean |drho| 0.1366 -> 0.0768.** The Fisher->MCMC
step now IMPROVES our covariance, as it does DESI's. The asymmetry §139 and §140
spent a day on is gone: it was the sampler failing to marginalise, and solving
those six parameters analytically removes it.

### The validation, and it is the strong kind

For linear parameters the Fisher is EXACT, so `sigma_MCMC/sigma_Fisher` must be
1. Before and after:

```
  sigma_MCMC / sigma_Fisher     qiso    qAP     fsr      m
    no marginalisation          1.10   1.01    0.89   0.74
    --marg-linear               1.14   1.09    0.95   1.07
```

Per tracer, `sigma(m)` goes 0.794/0.766/0.784/0.820/0.599/0.702 ->
1.178/1.087/1.049/1.032/0.770/1.017. Two independent methods -- analytic
marginalisation inside the chain, Schur marginalisation in the Fisher -- now
agree where they previously differed by 25%. Mean |deviation from 1| 0.131 ->
0.102.

This also settles the `|F_a|^{-1/2}` determinant question empirically without
reading desilike's source: **if that term were being dropped and it mattered,
the marginalised chain would not land on the Fisher.** It does, to ~5%.

### Two checks run before believing it

- **The MCMC block moved on all 24 entries; the Fisher block correctly did
  NOT.** Schur and analytic marginalisation are the same operation for linear
  parameters, so an unchanged Fisher is the expected result, not a failure. (My
  first null test flagged it as `FAIL` -- that test was built for §135 to detect
  a COVARIANCE change and is the wrong instrument here.)
- **`|drho| = 0.0768` on both rows is a genuine coincidence**, not a bug:
  0.076811 vs 0.076815, with per-tracer values differing substantially (BGS
  rho(qiso,qAP) +0.033 vs +0.086; LRG2 +0.275 vs +0.180).

### ⚠️ Not a like-for-like comparison

0.265 against DESI's 0.308 does **not** mean our covariance beats theirs. Our
chains use the analytic marginalisation and DESI's do not -- one estimator was
improved and the other was not. `mcmc_sweep_20260826_105342` runs DESI's bundle
with `--marg-linear` to close that; until it lands the defensible statement is
that our covariance is now in the same CLASS as DESI's on the joint metric,
which it demonstrably was not before.

### What survives of §140

Its diagnosis -- the sampler under-marginalises the linear nuisances -- was
right, and the fix works. What §140e correctly killed was the claim that this
was covariance-SPECIFIC. It is universal (0.507 ours, 0.595 DESI's), so it never
explained the asymmetry; it just happened to hurt us more. Why it hurt us more
is still unexplained.

## §144 — the score table put a fiducial Fisher beside a dr1_map MCMC, and §144b retracts what that was worth

### The defect

`score_vs_desi` sourced its two rows from different cosmologies. The Fisher row
came from `_cov_series_targets`, i.e. `our_forecast` pinned to `FID_SAMPLE`; the
MCMC row came from chains that sampled `dr1_map`. Every "Fisher → MCMC"
improvement in that table therefore carried a cosmology change inside it. The
`sigma` and `rho` plots had the same split — a circle and a diamond in one color
differed by cosmology *and* estimator — and `plot_score`'s left panel was
Fisher-only, so the MCMC never appeared there at all.

This is the same class as §130c, which had already flipped thecov's estimator
conclusion once by mixing cosmologies.

### The fix

`_load_run_fisher` reads the `fisher` block each chain stores, at the cosmology
it sampled. `_series_fisher` chooses between that and the fiducial build, and
`--fisher-cosmo {fiducial,chains}` exposes the choice on `sigma`, `rho` and
`score`:

- **`fiducial`** (default) — the frame the thecov kernels, window and covariance
  are built in, and the frame DESI's EZmock ShapeFit covariance is built in.
  The question "how does this covariance compare to DESI's".
- **`chains`** — matched to the chains. The question "what does the estimator
  do", which is only meaningful at one cosmology.

`chains` tags the output filename; the default keeps existing names. The left
panel now draws both estimators, ranked by MCMC, with a chainless series kept as
a hatched Fisher-only bar rather than dropped.

Neither setting reproduces DESI. Per `mcmc.py:cosmology`, their sigmas come from
an EZmock covariance at the FIDUCIAL with only the theory at the best fit —
§71's third cell, still unbuilt. **But for the `bundle_full` series `chains` IS
that configuration**: `--desi-cov` passes the bundle's published matrix as
`cov_override` (`mcmc.py:621`), so it does not move with our cosmology. D at MAP
+ C at DESI's fiducial-built covariance is exactly DESI's setup, and it scores
0.510 against the 0.478 the fiducial default gives.

### 🔴 §144b — retraction: the cosmology is worth ~3%, not a factor of two

This entry originally justified the change with "thecov reads D_J 1.572 at the
fiducial against 0.805 at dr1_map". That number was wrong, and the error was
comparing two things at once: 1.572 is the `windowed` series (NO window on the
derivatives) at the fiducial, 0.805 is `windowed_conv` (with it) at dr1_map.
Measured one change at a time:

```
window on derivatives, both at fiducial :  1.572 -> 0.828
cosmology, windowed_conv, fid -> dr1_map:  0.828 -> 0.805   (~3% in the MEAN)
```

⚠ That "~3%" is a mean over six tracers, and §144c below shows it conceals
a −4.9% to +11.7% per-tracer spread. Do not quote it as a per-tracer bound.

The window is nearly all of it. 0.828 is also §133's recorded number for this
series, which is what caught it. §71 had already measured this axis at +1.4 to
+3.4% on sigma and declined to rerun a sweep for it. That call was right about
the MCMC sweep and wrong about the Fisher cell it declined alongside it — see
§144c, which builds that cell for minutes of compute and finds the spread is
not uniform.

A second error fed the first: the chains were invoked as the `windowed` series
when their `RUN.md` says `window ours` + `windowed_cov 1`, i.e. `windowed_conv`.
The tell was in the logs the whole time — 7 varied parameters after
marginalizing 6 of 13, where unwindowed would be 5. Because the bars are
chain-sourced, only the label and color were wrong, but they were wrong
silently. The registry comment claiming that series is "Fisher only — the chains
predate the window" was stale and is now corrected.

### Where the six tracers land

Both estimators, `--fisher-cosmo fiducial`:

```
method                                        est   n  |sigma/DESI-1|    |drho|   Jeffreys D
thecov windowed cov + our window           Fisher   6           0.110    0.1288        0.828
thecov windowed cov + our window             MCMC   6           0.125    0.0768        0.265
DESI full syst bundle + its window         Fisher   6           0.140    0.1228        0.478
DESI full syst bundle + its window           MCMC   6           0.156    0.0759        0.328
```

Three things this separates that the mixed table could not:

- **On sigma our covariance leads** — 0.110 against 0.140 — and it leads under
  `chains` too (0.116 vs 0.149). Holding under both cosmologies is what makes it
  worth believing.
- **On the full 4x4 it does not** — 0.828 against 0.478. Ours is better on scale
  and worse on orientation, and `|drho|` says the same (0.129 vs 0.123).
- **The estimator is almost pure orientation.** Fisher → MCMC barely moves sigma
  (0.110 → 0.125, slightly WORSE) while `|drho|` nearly halves, 0.129 → 0.077.
  Both covariances land at essentially the same MCMC `|drho|` (0.0768, 0.0759)
  from very different Fishers, so the chains recover DESI's correlation
  structure largely independently of which covariance produced it.

Per tracer, D_J against DESI, `--fisher-cosmo chains` (the estimator question):

```
tracer   Fisher ours   MCMC ours   Fisher DESI   MCMC DESI
BGS            1.560       0.235         0.916       0.411
ELG2           0.853       0.316         0.565       0.241
LRG1           0.494       0.522         0.381       0.547
LRG2           0.607       0.150         0.279       0.113
LRG3           0.790       0.104         0.565       0.185
QSO            0.527       0.360         0.355       0.551
mean           0.805       0.281         0.510       0.341
```

Substituting DESI's covariance improves the Fisher for all six (paired
t = -3.85, p = 0.012). It does NOT improve the MCMC: two better, three worse,
one flat, mean 0.281 → 0.341 at t = +1.35, **p = 0.24**. Do not read that
ordering as established. An earlier reading here — that DESI's covariance makes
the chains worse — is not supported at n = 6.

A sampler explanation for it was also tried and fails: `corr(dtau, dD_J) = +0.57,
p = 0.24`, with QSO contradicting it outright (tau improved 4.6% while D_J
worsened 53%).

### §144c — §71's third cell, and what "~3%" was hiding

§144b left the cosmology axis described as "~3%". That is a MEAN, and the mean
conceals the effect entirely.

DESI's configuration is derivatives at their best fit with a covariance built at
the FIDUCIAL (`mcmc.py:cosmology`, from §71). This pipeline's single
`--cosmology` knob moves both at once, so it has to be assembled: build C at the
fiducial, then place the derivatives at dr1_map with that C substituted —
`cosmo=` sets the derivatives, `cov_override=` cancels the covariance half of
the same move. §71 tabulated this cell as unmeasured and declined to build it.
Measured now, D_J against DESI DR1, thecov windowed + our window:

```
tracer     fid    DESI-cfg     map     fid -> DESI-cfg
BGS      1.668       1.586    1.545        -4.9%
LRG1     0.448       0.479    0.501        +6.9%
LRG2     0.636       0.627    0.599        -1.4%
LRG3     0.877       0.848    0.761        -3.3%
ELG2     0.857       0.884    0.799        +3.2%
QSO      0.480       0.536    0.497       +11.7%
mean     0.828       0.827    0.784        -0.1%
```

**Three up, three down, cancelling to 0.1% in the mean.** So "the derivative
cosmology makes no difference" — asserted here briefly from that mean — is
wrong: it is worth −4.9% to +11.7% per tracer. §71's prediction that the third
cell's sign is not inferable from the other two holds exactly: 0.827 is not
between 0.828 and 0.784, and per tracer it lands outside on either side.

It reshuffles the ranking rather than shifting it. BGS is our worst tracer and
DESI's configuration IMPROVES it; QSO is among our best and it gets worse. A
per-tracer closure claim — which is how §86 reads — is sensitive to this.

**What moves the answer is the COVARIANCE's cosmology, not the derivatives'.**
Rows 1 and 2 differ only in the derivative cosmology and agree in the mean; rows
2 and 3 differ only in the covariance's and are 5% apart. That is why a closure
test wants C at the fiducial: DESI's published sigmas carry a fiducial-built
EZmock covariance, so scoring against them with a MAP-covariance sigma compares
a different (arguably better) estimate to theirs and books the difference as
pipeline error.

`--fisher-cosmo desi` builds this configuration (`_desi_config_targets`). Three
settings, three questions:

- **`desi`** — closure against DESI's published values. Two likelihood builds
  per tracer, so the figures rebuild covariances from the randoms.
- **`fiducial`** (default) — every ingredient at one cosmology; the clean
  comparison BETWEEN covariances.
- **`chains`** — matched to the chains; the only setting in which Fisher vs
  MCMC is an estimator comparison.

### Also

- Equivalent-sigma annotations dropped from the bar labels; `_dj_equiv_sigma` is
  kept but unreferenced.
- Panel subtitles stripped to the panel description. A one-line cosmology note
  was added and then removed: under the default the panels genuinely ARE mixed
  (the MCMC can only be at dr1_map — all 11 sweeps sampled there and a posterior
  cannot be relocated), and a single line reading "Fisher at fiducial, MCMC at
  dr1_map" was taken as a claim that the whole figure sat at the MAP.
  `_cosmo_note` is kept for when a fiducial sweep makes it worth stating again.
- `colour` → `color` in the three plot-facing strings. Comments and docstrings
  are untouched and left for their own commit.

**CORRECTION (2026-09-08):** both functions this entry says are "kept" have
since been deleted as dead code — `_dj_equiv_sigma` when the score figure moved
to `plotting/score.py`, which owns the one surviving copy (bao calls it;
shapefit never did), and `_cosmo_note` on its own, never having been called.
The reasoning above still holds: a one-line cosmology note on a mixed figure
reads as a claim about the whole figure. It just no longer has a helper waiting
for it.

## §145 — the kernel rescale carries N_tracers but not cosmology; half fixed, half made measurable

### What was believed

§122 established the frozen-kernel rescale: build thecov's window kernels once
at the fiducial, then correct each design point with a scalar `r`, the FKP
shot-noise ratio, applied as `(1, r, r²)` to the three kernel blocks. That was
validated against kernels actually built at each density — residual 1.4% (QSO)
to 13.7% (ELG2) on the covariance diagonal — and it fixed a −67% error.

What was not noticed is that `r` answers only the **N_tracers** axis.
`bao/core.py:261`:

```python
def _nz_scale_factor(tracer_bin, n_tracers, data_release="dr1"):
    """alpha = N_tracers / N_dataset, the uniform rescaling of n(z)."""
    return float(n_tracers) / ref
```

A pure count ratio, with no cosmology term. But the quantity the shot noise
depends on is the comoving density `n̄ = N/V`, and **two** things move it: the
count, and the volume. The emulator varies cosmology across its whole prior box
and the kernels never saw it.

### How large the volume term is

Comoving shell volume per tracer, relative to the fiducial. In Mpc/h units
`χ(z)` depends on `Ω_m` alone for flat ΛCDM, so this is a one-parameter family:

```
V(Om)/V_fid       BGS     LRG1     LRG2     LRG3     ELG2      QSO
fiducial        1.000    1.000    1.000    1.000    1.000    1.000
DR1 MAP         1.016    1.026    1.034    1.042    1.052    1.053
box 0.10        1.225    1.413    1.598    1.836    2.186    2.280
box 0.20        1.109    1.187    1.254    1.328    1.421    1.440
box 0.50        0.863    0.795    0.749    0.707    0.665    0.659
box 0.80        0.706    0.590    0.524    0.470    0.419    0.413
```

Fiducial → DR1 MAP is 1.6–5.3%, consistent with §71's +1.4 to +3.4% σ shift and
with §144b's 0.828 → 0.805 in D_J. Across the training box — `Ω_m ∈ [0.01, 0.99]`
per `core.py:145`/`:252` — it is a factor of 5.5, and `n̄` is wrong by that factor.

### Why `n_factor`'s machinery could not absorb it

`n_factor` is a **uniform** multiplier: every object's density scales
identically, which is exactly why `_shotnoise_ratio` can compress 10–37M randoms
to a 1-D histogram in `NX` and discard z. A cosmology rescales `NZ(z)` by
`dV_fid/dV_new(z)`, which varies **within** a tracer's z range and across
tracers — 1.23 (BGS) against 2.28 (QSO) at the same `Ω_m`. The 1-D compression
cannot represent that.

### Tier 1 — the shot-noise half, fixed

Same algebra, one dimension up. `NZ = NX · n_factor · J(z)` with
`J = dV_fid/dV_new`, and `I22/I12 = Σ(NZ·t)/Σ(t)`, `t = w/(1 + NZ·P0)²`, with
`w_FKP` recomputed at the design density as §122 requires. `J = 1` reduces to
the 1-D form exactly. New in `bao/windowed_cov.py`:

- `_random_redshifts` — recovers z by inverting `χ_fid` from `|POSITION|`. The
  catalog has no `Z` column, but `_load_randoms` **built** the positions as
  `χ_fid(z)·n̂`, so this is exact and leaves `thecov_kernels` (which runs on
  NERSC against a different environment) untouched.
- `_nz_jacobian(z, cosmo)` — written as `(χ_f/χ_n)²·(dχ_f/dχ_n)` so the `z→0`
  limit stays finite rather than 0/0.
- `_nxz_hist` — the compression over `(NX, z)`.
- `windowed_gaussian_cov(..., cosmo=None)`; `shapefit/core.py` passes the sample
  cosmology.

**The fiducial path is bit-identical.** `cosmo=None` takes the original 1-D
branch untouched, deliberately *not* the 2-D one: a 2-D binning of the same
randoms does not reproduce a 1-D one exactly, and every kernel on disk and every
number in this file came through that branch.

Measured on LRG2 (`r`, kernels frozen at fiducial N=1):

```
     Om     N=1.0     N=0.5     N=1.5    r(cosmo)/r(fid)
 0.3152    1.0000    1.9671    0.6715             1.0000
 0.2965    1.0310    2.0276    0.6924             1.0310
 0.2000    1.2440    2.4435    0.8362             1.2440
 0.1000    1.5753    3.0899    1.0602             1.5753
 0.5000    0.7515    1.4813    0.5040             0.7515
```

+3.1% at DR1's MAP, +58%/−25% at box edges, and the two levers compose.

### What Tier 1 does NOT fix

- **Terms 0–8 (W22×W22).** After the `I22²` division these carry no density —
  §122's point — but they do carry the GEOMETRY, and a cosmology change
  physically relocates every random. No block rescale reaches that.
- **`_desi_shot_renorm`'s `A_mesh`** (§133's `pk_renorm`) is a mesh
  normalization over the randoms' fiducial positions. Applying the Jacobian to
  its `I22` but not to `A_mesh` would be a half-fix, so it is left whole.

This axis is harder than the density one, not easier: changing `N_tracers` moves
no random at all, only weights, which is why frozen geometry survives it at
1.4–13.7%. Changing cosmology moves all of them.

### 🔴 Tier 1 is UNVALIDATED and is live

It is principled — the same algebra §122 validated, extended to a z-dependent
density — but it has **not** been scored against kernels built at the true
cosmology, because until this entry none could be built. Until it is, it cannot
be ruled out that the shot-noise and cosmic-variance errors were partially
**cancelling**, in which case correcting one alone makes the total worse. That
is not hypothetical here: §132 is "the windowed covariance's amplitude agreement
is two errors cancelling", and §133's finding was two §46 causes compounding.

It is wired into `shapefit/core.py` now, so training data generated before that
measurement inherits an unvalidated change. Either gate it off or do not
generate production data until the scoping run below returns.

### Making it measurable

`bao/thecov_kernels.py` hardcoded `DESI()`. That single
`comoving_radial_distance` call is the entire cosmology dependence of a kernel
set — it sets the randoms' comoving positions, and the window, the `I` integrals
and the mode counting all follow. Added `--omega-m`, plus:

- `util.thecov_kernel_path(..., omega_m=None)`. Off-fiducial names carry
  `_om0.2000` and **never** fall back to a fiducial file: a silent fallback
  would score the frozen-kernel approximation against itself and report zero
  error. Fiducial requests resolve to the existing names, so nothing on disk
  moves — in particular the multi-N sweep, the only per-density validation set.
- `scripts/make_nersc_joblist.py --omega-m`, emitting a 7th column only when
  asked, so six-column joblists are byte-identical.
- `scripts/nersc_thecov_kernels.sh` — `read -r LABEL PARENT ZMIN ZMAX P0 NF`
  would have folded a 7th field into `NF`, building at the wrong density under
  the wrong filename. Now reads an optional `OM`; tested against both widths.

Only `Ω_m`: in Mpc/h the kernel family is one-dimensional for flat ΛCDM, so a
small table can span it. The training box also carries `w0`/`wa`, which this
does not cover — it is a scoping tool, not yet a production knob.

### The scoping run

`scripts/joblist_om_scoping.tsv`, 4 jobs (LRG2 and QSO at `Ω_m` = 0.20, 0.50),
array `0-3`. LRG2 is the best-characterized bin; QSO has the widest z range
and the largest volume swing. It answers three
questions at once: how wrong frozen fiducial kernels are off-fiducial, whether
Tier 1 helps or hurts, and whether a scalar `V_fid/V_new` on terms 0–8 captures
the cosmic-variance part — which would finish this axis as cheaply as the
density one and avoid building a kernel table at all.

Submit on NERSC from the repo root:

```bash
JOBLIST=scripts/joblist_om_scoping.tsv ./scripts/submit_nersc_kernels.sh --array=0-3
```

`ANALYSIS` (shapefit) and `KMAX` (0.2) default correctly for this joblist.

⚠ An earlier version of this entry said the run fits "inside the debug queue's
5-job cap". The job COUNT does, but Perlmutter's debug QOS caps walltime at 30
minutes and these kernels take ~2 h each, so debug cannot run them at all. Use
the script's own defaults (`--qos=regular --time=05:00:00`). The 5-job debug cap
recorded in `project_config_space_gen_ops` is real; it is simply not the binding
constraint here.

Check the log prints `cosmology: Omega_m = 0.2000 (fiducial 0.3152)`. If that
line is absent the flag did not reach the builder, and the run would produce
four FIDUCIAL kernels under off-fiducial names — the one failure mode that would
silently report zero error, which is exactly what this run exists to rule out.

## §146 — 🔴 every sampled Gaussian prior was counted twice; σ(m) is ~9% too tight in every chain

Found in a parallel session working the BAO path, verified here.

### The bug

`desilike`'s likelihood `__call__` returns the log-POSTERIOR, not the
log-likelihood. `desilike/likelihoods/base.py:413`:

```python
return self.loglikelihood.ravel()[0] + self.logprior.ravel()[0]
```

with `:374` folding in `pipeline.params.prior(**pipeline.input_values)` and
`:364` adding the solved parameters' priors at their solved values. So
`float(likelihood(**params))` already contains every prior.

`shapefit/mcmc.py:make_log_prob` then added them again:

```python
lp = sum(pr(xi) for xi, pr in zip(x, priors))   # priors, first count
ll = float(likelihood(**dict(zip(names, x))))    # loglike + priors, second
return lp + ll
```

A Gaussian prior of width `s` applied twice acts as width `s/√2`. Uniform priors
are immune — 0 inside the range, −∞ outside, and doubling either is a no-op — so
the exposure is exactly the **Gaussian-priored SAMPLED** parameters.

### Verified, not inferred

`lik() − loglikelihood` equals `logprior` exactly, at every point, in both modes
(LRG2, rept):

```
marg_linear=False (11 varied)   gaussian & sampled: b2p bsp alpha0p alpha2p sn0p sn2p
  fiducial      lik-loglike =  0.00000
  b2p +1 sigma  lik-loglike = -0.50000    = -0.5 * 1^2
  b2p +2 sigma  lik-loglike = -2.00000    = -0.5 * 2^2

marg_linear=True (7 varied)     gaussian & sampled: b2p bsp
  fiducial      lik-loglike = -28.96873
```

Two consequences of that second block:

- **`--marg-linear` reduces the exposure from six parameters to two, it does not
  remove it.** `b2p` and `bsp` stay sampled at `norm(0, 5)`.
- **Solved parameters are NOT doubled.** The −28.97 is `base.py:364` plus the
  `|F_α|^{−1/2}` term; those parameters are absent from `varied_params`, so
  `make_log_prob`'s `lp` loop never sees them.

### Size, at Fisher level

Rebuilt the Fisher with `b2p`/`bsp` narrowed to `5/√2`, which is what a doubled
prior does:

```
tracer     qiso      qap     fsr_frac    sigma_m
LRG2     -0.02%   -0.00%      -1.78%     -9.77%
BGS      -0.01%   -0.01%      -1.47%     -8.76%
QSO      -0.08%   -0.01%      -2.42%     -9.51%
```

**The signature is specific: `m` too tight by ~9%, the BAO dilations untouched
below 0.1%.** That is what the parameter content predicts — the one-loop bias
terms are degenerate with the ShapeFit slope and nearly orthogonal to `qiso`,
`qap`.

This is a Fisher proxy for a chain effect, and `build()`'s own docstring warns
that curvature statements do not transfer cleanly to a marginal posterior. Treat
the ~9% as the scale, not the measurement.

### What it invalidates, and what it explains

Every ShapeFit chain on disk — all 11 sweeps — sampled with the doubled prior.
`σ(m)` and the ρ block in §139–§144 carry it, as do the MCMC points on every
published figure.

It also lands on two earlier conclusions:

- **§118/§140 read `b2p`/`bsp` at 0.07–0.21 of their Fisher width as
  under-sampling.** An over-constrained prior produces exactly that signature,
  and none of §118's three tests (32/64/128 walkers, `DEMove`, the walker ball)
  could distinguish them. §140e already withdrew the claim that under-sampling
  explained the D_J asymmetry; this supplies a mechanism for part of what was
  left.
- **The §130-era prior realignment could not have caught it.** That work changed
  WHICH priors applied — Σ priors to σ=2, `b1`/`dbeta` informative priors
  removed, hard bounds widened — and concluded "alignment did NOT close the
  Fisher-vs-MCMC gap (1.044 → 1.040)". A double count survives any such
  realignment untouched, because it is about how many times a prior is applied,
  not which one.

⚠ **Expect the fix to make chains WIDER than the Fisher on `m`, not closer.**
§142 records `σ(m)/σ_Fisher = 1.07` under `--marg-linear`; undoing a −9% bias
puts it near 1.18. That is the correct direction and should not be read as a
regression.

### The fix, and the test that has to fail without it

`make_log_prob` returns `ll` alone. `lp` is still computed — it rejects
out-of-range proposals before an expensive likelihood call — just not added.

`tests/test_prior_not_double_counted.py`, three tests, each guarding a different
failure:

- the **premise**: `lik()` really is `loglikelihood + logprior`. If desilike ever
  returns a bare log-likelihood, this fix silently inverts into dropping every
  prior, and this fails first.
- the **regression**: `log_prob(x) == float(likelihood(**x))`, evaluated 1σ and
  2σ off-centre in a Gaussian-priored parameter. At the fiducial, or on a
  uniform-priored parameter, it would pass on broken code.
- the **over-correction**: out-of-range proposals are still rejected, so deleting
  `lp` outright is caught too.

Confirmed the middle one actually discriminates: reintroducing `return lp + ll`
fails it while the other two still pass. Without that check the suite could not
tell the two states apart.

### Scope

`bao/mcmc.py` was already fixed (§104b) and its closed-form path adds `lp`
correctly, since `_fast` returns a pure χ². `bao/config_space.py` is exempt — it
builds its own χ² via `_chi2_marg` and never calls a desilike likelihood inside
the sampling loop. A repo-wide grep for the `lp + ll` pattern returns only those
two sites.

## §145a — 🔴 Tier 1 alone makes the covariance WORSE; gated off, and the cheap Tier 2 located

⚠ **Numbers superseded by §145c.** The frozen-vs-true comparison below
compared density AND geometry; the conclusion (Tier 1 alone is harmful) survives
re-measurement, the numbers do not.

§145 fixed the density half of the cosmology axis and left the geometry half,
noting it was unvalidated and that partial cancellation between the two could
not be ruled out. It could not, and it wasn't.

### The measurement §145 was waiting for

Kernels built at Ω_m = 0.20 and 0.50 for LRG2 (NERSC, `--omega-m`), scored
against the frozen-fiducial answer with everything else held identical — the
theory vector is captured from the real `core.py` call, so the ONLY difference
between the three arms is the kernels.

```
LRG2, sigma ratio to the TRUE-kernel answer

Omega_m = 0.20        qiso     qap    f_sigmar     m
  frozen             1.101   1.094     1.095    1.071
  frozen + Tier 1    1.174   1.153     1.136    1.094

Omega_m = 0.50        qiso     qap    f_sigmar     m
  frozen             0.882   0.887     0.889    0.916
  frozen + Tier 1    0.822   0.837     0.854    0.895
```

**Tier 1 moves every target away from truth, at both cosmologies.** Covariance
diagonals say the same: frozen sits at 1.079 / 0.906 of true (median), Tier 1 at
1.143 / 0.852.

### Why — and it is not a bug in Tier 1

A larger comoving volume does two OPPOSING things to σ:

- more modes → cosmic variance **down** → σ down
- lower `n̄ = N/V` → shot noise **up** → σ up

The frozen kernels miss both, and they partially cancel. Tier 1 corrected only
the shot-noise half, which broke the cancellation. Tier 1 is right in isolation;
it is the *pairing* that is wrong. §132 ("two errors cancelling") and §133 (two
§46 causes compounding) are the same shape, now three for three.

### Gated off

`shapefit/core.py` no longer passes `cosmo=` into `windowed_gaussian_cov`, so
production reverts to plain frozen kernels — 7–12% off at these Ω_m instead of
9–18%. The code, the Jacobian and `tests/test_nz_jacobian.py` all stay: Tier 1
becomes correct the moment the other half exists, and deleting it would mean
rediscovering it.

### Where Tier 2 actually is, and it is cheap

If `C ∝ 1/V` then `σ_frozen/σ_true = √(V_true/V_fid)`:

```
Omega_m    V_true/V_fid    sqrt      measured (frozen/true)
   0.20        1.254      1.120          1.07 - 1.10
   0.50        0.749      0.865          0.88 - 0.92
```

A **scalar volume rescale on the cosmic-variance blocks (0–8)** captures the bulk
of it, leaving ~2–5% against the 7–12% raw error. So the geometry half likely
does NOT need an interpolated kernel table — it needs one factor, at Tier 1's
cost. That is the next thing to build, and it must be re-measured against these
same true-Ω_m kernels before either half goes back on.

The kernels do also deform structurally — the coupling axis runs 49 (fiducial),
53 (Ω_m 0.20), 45 (Ω_m 0.50), since the box size sets how far the window
couples. No block rescale can reproduce that, which is what the residual few
percent presumably is.

### Scaffolding

`bao/windowed_cov.py` gains `_load_geometry(..., omega_m=)` and
`windowed_gaussian_cov(..., true_omega_m=)` — the ground-truth arm, playing the
role `frame_fixed=False` plays on the density axis. Both default to `None` and
are inert for every existing caller, BAO included.

`omega_m` had to join `_load_geometry`'s cache key. Without it a request for
true-Ω_m kernels is served the cached FIDUCIAL geometry and the comparison scores
a file against itself, reporting zero error — the one answer this measurement
must not be able to fake. Same reason `analysis` and the grid are already in
that key.

### Two corrections to §145

- **"~2 h each" is wrong.** Measured: LRG2 at Ω_m 0.5 took 1.8 h; QSO at Ω_m 0.2
  projects to 21.6 h and hit the 5 h wall at 7/38 kernels. Cost scales with the
  random count AND the box size, so **low-Ω_m runs are systematically more
  expensive** — the opposite of a fixed per-kernel cost. Relaunch QSO with
  `--time=24:00:00`; `set_resume_file` means it resumes rather than restarts.
- Combined with the debug-QOS correction already recorded, §145 was optimistic
  about compute twice.

### Still open

This is LRG2 only. QSO is shot-noise dominated (`<nP0>` 0.165 against LRG2's
3.67), so the cancellation that makes Tier 1 harmful here may not balance the
same way there — which is now a reason to finish the QSO kernels rather than
skip them.

## §145b — the cosmic-variance half: helps on D_J, hurts ρ, still gated

⚠ **Superseded by §145c.** Same harness bug: the σ/ρ/D_J verdicts and the
five-point Ω_m curve are all inflated, and the "D_J favours it" conclusion holds
for LRG2 only — it HURTS QSO. What was measured on the kernel arrays themselves
(the V_fid/V_new ratio, flatness in k, the coupling-axis deformation) stands.

§145a gated Tier 1 off and located the missing piece: the cosmic-variance blocks
(0–8) carry the survey geometry frozen at the fiducial, and a Gaussian
covariance goes as `1/V`, so they are wrong by `V_fid/V_new`. Built and measured
against the LRG2 kernels at Ω_m = 0.20 and 0.50.

### The form was verified, not fitted

Ratio of the TRUE kernels' CV blocks to the frozen ones, centre-aligned on the
coupling axis (shapes differ: 49 fiducial, 53 at Ω_m 0.20, 45 at 0.50):

```
Omega_m   predicted V_fid/V_new   measured median   per-k-bin spread
   0.20          0.8000               0.8075         0.759 - 0.837
   0.50          1.3383               1.3672         1.287 - 1.499
```

Median right to 0.9% and 2.2%, and **flat in k** — no tilt across the 38 bins,
with scatter consistent with the 5000-mode Monte-Carlo floor §122 puts at
±8–13% in the worst eigendirection. Flatness is the load-bearing part: §122
records that a k-TILT is worse than an amplitude error because the σ compression
hides it. A factor with the right median and a tilt would have looked fine in σ
and been wrong in the covariance.

`cosmo=` now drives BOTH halves, deliberately — §145a showed the shot-noise half
alone is harmful, so making them separately switchable would only preserve the
ability to reproduce the broken state.

### Four measurements, and they do not agree

LRG2, against the true-kernel answer:

```
                        Om=0.20   Om=0.50
sigma, mean |ratio-1|
  frozen                  9.0%     10.7%
  frozen + full           7.5%      6.2%      <- better
  frozen + Tier 1 only   14.0%     15.2%      (S145a)

covariance diagonal, median |dev|
  frozen                  7.9%      9.4%
  frozen + full           8.5%      6.2%      <- WORSE at 0.20

mean |rho - rho_true|
  frozen                 0.0050    0.0062
  frozen + full          0.0182    0.0198     <- 3-4x WORSE at both

D_J vs the true 4x4
  frozen                 0.0621    0.1086
  frozen + full          0.0550    0.0490     <- better at both
```

**D_J is the metric that sees scale and orientation together, and it favours the
correction.** An entry drafted before D_J was computed predicted the opposite,
reasoning that six of the ten targets (the ρ block) degraded against four
improving. That reasoning was wrong: D_J is dominated by scale here. A 7–10% σ
error contributes ≈0.07 on its own (`0.5k(c²+1/c²−2)` = 0.070 at c = 1.098,
matching the measured 0.062–0.109), while |Δρ| = 0.019 on correlations of
0.5–0.6 is a ~3% shift and contributes far less. **Counting targets is the wrong
instinct; the metric weights them very unequally.**

### The finding worth more than the correction

**Frozen kernels are excellent for ORIENTATION and mediocre for SCALE.**
|Δρ| = 0.005 against a Fisher-vs-DESI gap of ~0.12 (§144) — so the
cosmology-frozen geometry is nearly irrelevant to the ρ block, while costing
7–12% on σ. Nobody had measured this. It means the frozen-kernel residual should
be budgeted as a **scale-only** error, which is a much better-posed problem than
a general covariance error.

### Context: this axis is ~10% of the discrepancy

Frozen sits 0.05–0.11 in D_J from the true-kernel answer; our covariance sits
**0.828** from DESI (§144c). So kernel freezing is real and worth
characterising, but it is not where the gap lives.

### Still gated

`shapefit/core.py` does not pass `cosmo=`. Not because the evidence is against —
D_J now favours it — but because this is one tracer at two cosmologies, and
today produced three physically-motivated corrections that looked right and
failed their measurement (Tier 1; the fiducial-Fisher framing of §144b; the ρ
prediction above). QSO is the falsification test: it is shot-noise dominated
(`<nP0>` 0.165 against LRG2's 3.67), so if the cancellation account is right,
Tier 1 ALONE should help there rather than hurt. Enable only after that.

`scripts/joblist_om_curve.tsv` adds LRG2 at Ω_m = 0.10, 0.35, 0.80, giving a
five-point curve with the two already built. The residual's growth with |ΔΩ_m|
is entirely unmeasured — two points cannot distinguish "mild across the box"
from "fine to 0.15, then divergent" — and the training box runs [0.01, 0.99].

## §150 — 🔴 the N and Ω_m axes INTERACT, and in opposite directions per tracer

§145c derived `D_J ≈ k(ΔV/V)²` from six points and concluded the frozen-kernel
error is set by geometry alone — the tracer's z-range, not its density — so the
residual could be predicted across the training box without building kernels.
**All six points were at DR1 density.** §149 had just shown that in this
pipeline two effects that look modest alone can interact by as much as either
main effect, which is what prompted checking.

### The test

The harness already had the knob, and its own help said what it was for:
"vary it only to check the two axes do not interact." Both arms rescale to the
same density, so the contrast stays frozen-fiducial-geometry vs
kernels-built-at-this-Ω_m; what changes is the density at which that contrast is
evaluated. N = 1.0 is included in the SAME run rather than compared against
§145c's recorded numbers.

```
tracer  n_factor    D_J frozen vs true
                     Om=0.20   Om=0.50
LRG2      1.00        0.0153    0.0363     <- reproduces S145c exactly
LRG2      0.35        0.0032    0.0080     4.8x, 4.5x BETTER
QSO       1.00        0.0942    0.0943     <- reproduces S145c exactly
QSO       0.28        0.1810    0.2235     1.9x, 2.4x WORSE
```

**The axes interact, and the SIGN is tracer-dependent.** LRG2's frozen error
nearly vanishes at its sparse edge; QSO's roughly doubles.

Not explained by which regime the tracer is in: both move toward shot-noise
domination as N falls (LRG2 `<nP0>` 3.67 → 1.28, QSO 0.165 → 0.046) and they
move opposite ways. The mechanism has to be WHICH BLOCKS carry the geometry
error. As N falls, `r` grows and weight shifts from the W22×W22 cosmic-variance
blocks (0–8) onto the shot-noise blocks (9–13 at `r`, 14 at `r²`). A tracer
whose geometry error sits mostly in the CV blocks improves when sparse; one
whose error sits in the shot-noise blocks degrades. The two tracers evidently
differ in that split — which is exactly what the edges of the box cannot reveal.

### What this invalidates

**`D_J ≈ k(ΔV/V)²` is an N = 1.0 law.** It does not extrapolate along the
density axis, and the §145c conclusion that the residual is predictable from
geometry alone holds only on that slice.

**§145c's "this largely retires the cosmology axis as an emulator problem"
needs qualifying.** The worst frozen-kernel error now measured anywhere is
QSO at (N 0.28, Ω_m 0.50): **D_J 0.2235, ~18% equivalent σ** — larger than
LRG2 at Ω_m 0.8 (0.2034), and INSIDE the design box rather than at its edge.

**The gated correction's verdict flips with N as well as with tracer.**
`frozen+full` helps LRG2 at N = 1.0 (0.0153 → 0.0092) and hurts it at N = 0.35
(0.0032 → 0.0261, 8x worse). It stays gated, now for a second reason.

### What it does NOT establish

Both arms here use the same shot-noise rescale `r`, because
`windowed_gaussian_cov`'s true arm loads at `n_factor=1.0` hardcoded
(`bao/windowed_cov.py:583`). So this measures how the COSMOLOGY residual varies
with density. It does not test whether the density rescale itself degrades
off-fiducial — that needs a kernel built at both, and a code path that can load
one. None of the three branches combines the axes:

```
true_omega_m set    -> _load_geometry(tracer, 1.0,      omega_m=X)   cosmology truth
frame_fixed  (prod) -> _load_geometry(tracer, 1.0)                   both rescaled
frame_fixed=False   -> _load_geometry(tracer, n_factor)              density truth
```

`_load_geometry` takes both arguments; the callers never pair them. A fourth
branch is a small additive change with production untouched.
`scripts/joblist_joint_corner.tsv` (f658057) builds the two kernels it would
need: LRG2 at (0.35, 0.50) and QSO at (0.28, 0.50).

### 🔴 A harness trap that cost a run

`bao/frozen_kernel_check.py` (66fc90d, another session, today) looks like the
harness behind §145a–c and is NOT: it is hardwired to `analysis="bao"`,
`KMAX_COV = 0.30` and BAO targets (D_H, D_M, D_V). §145a–c came from
`frozen_vs_true.py` — shapefit grid, kmax 0.20, targets (q_iso, q_ap, fσ_r, m),
uncommitted, in the session scratchpad.

Running the BAO one returned plausible numbers on the wrong grid with the wrong
targets. **Two similarly-named harnesses for the same concept across two
analyses is the same collision class as the `mcmc`/`fourier_space` import
shadowing** — check the grid and the target names before trusting a comparison,
not the filename.

Two incidental findings from that misfire, both belonging to the BAO side:

- `kernels_QSO_n1.0_kmin0.01_kmax0.3_om0.2000.npz` is a PARTIAL CHECKPOINT,
  51/58 rows uncomputed. Caught by 6df0c79's guard rather than reaching a
  covariance. Their QSO off-fiducial point cannot be measured until it is
  rebuilt.
- `11af230` drops that harness's D_J→σ conversion as "wrong by 20-100x". §145c's
  equivalent-σ figures are on a DIFFERENT conversion and were re-checked here:
  inverting `D_J = ½k(c²+1/c²−2)` at k=4 gives 0.0153 → 4.5% and 0.2034 → 17.2%,
  matching what §145c printed. Those stand.

## §149 — the window crossing: neither factor carries it, the INTERACTION does

Production differs from the naive baseline in two ways that entered together
and were never separated: the covariance (thecov windowed instead of desilike's
unwindowed Gaussian) and the derivatives (convolved with our window instead of
left bare). Three of the four cells were named -- `ours`, `windowed`,
`windowed_conv` -- so the 2x2 could not be read. §144's "window 1.572 -> 0.828"
was the diagonal, quoted as if it were the window's effect.

`conv_only` fills the fourth cell: covariance OFF, derivatives ON. Fisher,
mean D_J over six tracers against DESI.

```
                       deriv unconvolved    deriv convolved
  cov unwindowed            1.448                1.077
  cov windowed              1.572                0.828
```

```
  main effect, derivative convolution      -0.371
  main effect, windowed covariance         +0.124   (WORSE)
  additive prediction for both-on           1.201
  measured                                  0.828
  INTERACTION                              -0.373
```

**The interaction is as large as the entire derivative main effect.** The
covariance alone makes things worse; the derivatives alone recover a third of
the gap; together they do more than the sum. The "derivatives and covariance
must share a basis" account, asserted since §128a on three cells, is now
measured.

### What this decides

**The kernels are load-bearing.** Adding thecov's windowed covariance on top of
already-convolved derivatives is worth 1.077 -> 0.828, 23%, even though the same
covariance costs 0.124 when the derivatives are bare. §145's Omega_m scaling,
the frozen-kernel error law and the NERSC kernel budget are all on the critical
path, not optional.

**The training generator's default is inadequate.** It builds unwindowed
Gaussian + SSC while every validation number since §128a is windowed. That is
the `ours` corner, 1.448, and the labels would inherit it.

### A caution about the summary columns

`conv_only` has the WORST mean |sigma/DESI-1| of the five rows -- 0.226 against
`ours`'s 0.188 -- and its |drho| is flat to four decimals (0.1364 vs 0.1363).
Both marginal summaries say "no better", and D_J improves by 0.371. The gain is
in joint structure neither mean sees. Do not read those two columns as a proxy
for D_J anywhere in this comparison.

### Scope

Fisher only, and the arithmetic above is on MEANS over six tracers. D_J is not
linear, so "interaction -0.373" is a statement about the mean, not about any
tracer. The per-tracer decomposition is unmeasured, and §144's per-tracer spread
(3-5x in every row) says it will not be uniform. LRG1 in particular is the
tracer where the MCMC does not beat the Fisher, and nothing here explains that.

### PD audit, because a warning in the log looked like it threatened this

The run printed `Covariance matrix is not positive definite. Worst of 4 negative
eigenvalues is -3.04e+04`. `conv_only` was the one path never exercised before
-- an unwindowed Gaussian on the window's OUTPUT k grid -- so the number the
conclusion rests on was also the prime suspect.

It is not. Measured directly:

```
  conv_only C_gauss   BGS +1.684e+04   LRG2 +8.419e+03   QSO +9.590e+03
                      0 negatives, cond 1e3-2e4, asym 0.00e+00 (exact)
  our windowed C_total, all six        0 negatives, minev +2.10e+02 .. +7.90e+03
  DESI bundle_full, all six            0 negatives, asym ~1e-16
```

`conv_only`'s C_gauss matches `ours`'s to 0.1% in minimum eigenvalue (1.6840e4
vs 1.6865e4 on BGS), which is the check that the two unwindowed cells really do
share a covariance and differ only in the derivatives.

The warning is thecov's RAW pre-slice matrix for LRG1, and `8512be5` had already
measured it on the BAO kmax=0.30 grid: LRG1 alone among six carries negatives,
and the FIT-GRID SLICE clears them. This reproduces that independently on
shapefit's kmax=0.20 grid -- same tracer, -3.04e+04 against -2.93e+04 there,
zero negatives after the slice. Nothing downstream sees the matrix that warns.

Note the "Covariance matrix is not symmetric" lines print for matrices that are
symmetric to machine zero downstream, so neither warning tracks what reaches the
Fisher. Measure eigenvalues; do not read the log.

## §147 — pricing the EFT nuisance convention: −45% to +41% on σ(q_iso), tracer-dependent

§134 established that the fiducial spectrum runs 15–26% high because every EFT
nuisance sits at its prior centre. `core.py:368` is sharper than "set to zero":
for REPT, `theory_fiducial_params` returns **`{b1p}` alone** — every counterterm
and stochastic term is never *named*, so it sits wherever desilike centres it,
"which is where DESI centres them too."

Nothing in the emulator's inputs (cosmology, `N_tracers`) determines those
parameters, so the convention is forced. Nobody had priced it.

### Where DESI's real spectrum wants them

Solved in closed form against DESI's **measured** P(k) with DESI's covariance —
`α̂ = (MᵀC⁻¹M + S⁻¹)⁻¹(MᵀC⁻¹r + S⁻¹α₀)`, `α₀ = 0`. A measurement, fed back
nowhere.

```
tracer   alpha0p    chi2 unfitted -> marginalised   (72 bins, 66 dof)
BGS      -2.01 s          209.6  ->  59.3
LRG1     +0.66 s
LRG2     +0.57 s          252.1  ->  50.3
LRG3     +3.57 s
ELG2     +0.20 s
QSO      -2.18 s          200.5  ->  74.1
```

χ²/dof falls to 0.76–1.12, so **our model fits DESI's actual measurement** once
the linear block floats. That is closure at the spectrum level and corroborates
§134 from an independent route.

⚠ **LRG3 wants `alpha0p` at +3.57σ — outside its prior.** An earlier three-tracer
version of this entry claimed "all within 2.2σ", which held for BGS/LRG2/QSO and
fails on the full set. On that tracer the data pulls the monopole counterterm
somewhere the prior does not really allow.

### The design matrix, and a correction to §134c

Linearity `μ(α) = μ₀ + Mα` holds to **1.3e-15**, so the six really are linear and
`--marg-linear`'s exactness argument is sound.

§134c recorded "column correlation 0.994 among the ShapeFit EFT nuisances",
which reads as a blanket figure. It is specifically **`alpha2p`↔`alpha4p`**:

```
             a0p    a2p    a4p   sn0p   sn2p   sn4p
   alpha0p  1.000  0.600  0.508  0.910  0.580  0.411
   alpha2p  0.600  1.000  0.994  0.349  0.920  0.778
   alpha4p  0.508  0.994  1.000  0.251  0.913  0.786
      sn0p  0.910  0.349  0.251  1.000  0.318  0.181
      sn2p  0.580  0.920  0.913  0.318  1.000  0.949
      sn4p  0.411  0.778  0.786  0.181  0.949  1.000
```

Physically sensible: only ℓ = 0, 2 are observed and the window mixes ℓ = 4 in, so
the hexadecapole counterterm is nearly indistinguishable from the quadrupole one.
It is a correlated *block*, not one bad pair, which is what §140/§142's
"near-degenerate block emcee cannot explore" rests on — that account stands.

### The price, all six tracers

Three arms, so the two channels separate. `nuisance_fid` reaches BOTH because
`params` feeds the synthetic mock *and* `_theory_ext`, whose power builds
`C_gauss`.

```
tracer  alpha0p   sigma(qiso)     mean sigma    D_J zero -> both   C: diag sigma
                   both/zero       both/zero
BGS      -2.01s      1.380           1.162       1.560 -> 2.065        4.58%
LRG1     +0.66s      0.843           0.898       0.494 -> 0.387        9.64%
LRG2     +0.57s      0.911           0.947       0.607 -> 0.592        2.12%
LRG3     +3.57s      0.551           0.720       0.790 -> 3.091       16.39%
ELG2     +0.20s      0.967           0.981       0.853 -> 0.877        1.95%
QSO      -2.18s      1.413           1.202       0.527 -> 0.994        1.34%
```

**σ(q_iso) spans −45% to +41%** — a factor of 2.6 between LRG3 and QSO, and the
*sign* follows the sign of `alpha0p`. A three-tracer version of this entry
reported "~40%", which had the magnitude roughly right and the sign wrong for
half the sample.

**The two channels COMPOUND, 6/6.** Every tracer moves further from `zero` when
the covariance follows the derivatives. This is the opposite of §145a, where
correcting one of two opposing errors made things worse — worth stating because
the §145a pattern was the expectation going in.

**The covariance channel is 1.3–16.4% on the diagonal σ**, not the "1–3%" a
three-tracer version claimed. That number was also *inferred* from a σ
difference; it is now measured directly (`|dC|/√(C_ii C_jj)`, and the diagonal σ
shift). The element-level median is ~0% against maxima of 6–41%, so the change is
concentrated in few entries rather than spread.

**LRG3 is the extreme case, not BGS/QSO.** D_J 0.790 → **3.091**, a factor of
3.9 — larger than anything else measured in this session. It is also where the
data pulls `alpha0p` hardest, where the covariance channel is biggest, and where
the MCMC gains most (Fisher 0.790 → MCMC 0.104). §86 already flags that bin as
anomalous; it is anomalous under this diagnostic too.

### What this does and does not establish

It **bounds a sensitivity**. It does **not** apportion the DESI gap, and the sign
says the convention is not the cause: D_J *worsens* at α̂ for four of six.

DESI **marginalised** their nuisances rather than fixing them, so α̂ is not "DESI's
answer" and moving there is not moving toward their configuration.

Better read as **expansion-point fragility of the Fisher**. Our Fisher already
marginalises these parameters (Schur, exact for linear ones per §142), and for a
Gaussian posterior the expansion point would not matter at all. That it matters
by tens of percent is a statement about non-Gaussianity — cf §130b, "the 4×4 is a
Gaussian approximation and the posterior is not Gaussian".

**The MCMC is NOT immune** — measured, see below. The expansion-point framing
survives, but "a chain explores rather than linearises" does not rescue it.

### The MCMC is not immune — LRG3, 8 chains

The prediction going in was that a sampler would absorb most of this, since the
Fisher's sensitivity is a statement about linearising a non-Gaussian posterior
and a chain does not linearise. LRG3 (the extreme case) at `nuisance_fid` =
prior centre vs `α̂`, 4 seeds each, `--marg-linear`, window ours, windowed
covariance, cosmology `dr1_map`, both channels live. **It does not.**

```
target            Fisher ratio   MCMC ratio      (α̂ / prior centre)
sigma(qiso)              0.551        0.556
sigma(qap)               0.605        0.565
sigma(f_sigmar)          0.718        0.733
sigma(m)                 1.005        0.834
```

The sampler tracks the linearisation to a few percent on the three targets that
move. σ(q_iso) is nearly HALVED in a fully sampled posterior. Seed scatter is
±0.0004 on σ(q_iso) against a shift of 0.0062 — 15× the noise, so this is not
chain noise (cf `feedback_mcmc_chain_noise_sparse_tracers`).

```
        D_J vs DESI      Fisher    MCMC
prior centre              0.790    0.136 ± 0.028
α̂                        3.091    2.580 ± 0.082
```

Sampling buys its usual orientation gain in BOTH arms — 0.79→0.14 and
3.09→2.58, the same ~0.5–0.65 absolute improvement — and then leaves the
nuisance dependence entirely intact. The two effects are additive and
independent. Estimator and convention are separate axes.

The prior-centre arm reproduces §144's `chains` cell for LRG3 (0.104) at
0.136 ± 0.028, 1.1σ. Those chains predate the §146 prior fix and these follow
it, so that agreement also says §146 did not move LRG3 measurably — consistent
with §146's own finding that the fix was sub-scatter.

**The arm that agrees with DESI is the one that did not look at DESI.** D_J
0.136 at the prior centre against 2.580 at α̂, where α̂ was fitted to LRG3's own
measured P(k). Read as closure this is the right sign: the forced convention,
chosen with no reference to the data, is the one that reproduces DESI's
published errors. It is not evidence that α̂ is wrong about the spectrum —
χ²/dof still falls to ~1 there — only that fitting the nuisances to the data
and then forecasting from that point is not the same operation as DESI's
marginalisation, and lands 3.9× further away.

Neither arm reached the convergence criterion: 16–28 τ of chain at the
2000-iteration ceiling against a 50 τ target. The σ are stable across seeds so
the ratios hold, but these are ceiling-stopped, not converged, and the D_J
values should carry that caveat. The α̂ arm mixes distinctly better — acceptance
0.47 vs 0.37, τ_max 72–98 vs 115–126 — which is a second, independent hint that
the prior centre sits somewhere awkward in the posterior.

One non-result: ρ(q_iso, fσ_r) appears to swing −7.4× (Fisher) against −0.43×
(MCMC). The ratio is meaningless — the denominator is 0.010 against ±0.021 seed
scatter, i.e. consistent with zero. Do not quote it.

Chains: `mcmc_sweep_20260902_003250` (prior centre), `mcmc_sweep_20260902_003302`
(α̂). RUN.md records the two as differing in exactly one field.

⚠ **The emulator ships Fisher labels and cannot ship MCMC** — hours per design
point against thousands of points. So this fragility rides into the training
labels regardless of what a chain would do.

### DESI publishes no stage-1 nuisances

Checked, because their published values would be a better-motivated convention
than the prior centre for the closure test. The DR1 full-shape VAC holds
`covariance/`, `likelihood/`, `recsym/`, `rotation/`, `spectrum/`,
`templates_spectrum/` — fit *inputs*, no `chains/` or `fits/`.
`shapefit_all_nolya.bestfit.minimum.txt` is the stage-2 compressed→cosmology fit:
its columns are cosmological parameters and per-tracer log-likelihoods, no
nuisances. The full-shape bundles carry data, covariance and window only.

It would not have solved the emulator's problem in any case — at a design point
with no DESI fit the convention is still forced.

### Plumbing

`build_shapefit_likelihood(..., nuisance_fid=)`, merged AFTER the theory is
constructed rather than where `params` is built, because for REPT
`theory_fiducial_params` returns `{b1p}` alone and the names can only be
validated against `theory.all_params`. Default `None` is a no-op, asserted
bit-identical on `C_total`.

`tests/shapefit/test_nuisance_fid.py` guards the trap that cost this measurement
a full run: setting the values on `likelihood.all_params` AFTER the build moves
only the derivatives, because `C_gauss` already exists by then — which silently
made the "derivatives only" and "both channels" arms byte-identical.

### Three retractions from the process, all of which looked plausible

- **`alpha0p = -4.03σ`** — `p.value` on `lik.all_params` returns the theory's
  DEFAULTS, not the HOD-derived values the observable was built with, so setting
  "every parameter explicitly" moved the model 27.65%. Caught by an unfitted χ²
  of 583.3 against an independent direct calculation of 252.1.
- **A negative χ² (−3.5, BGS)** — `-2·loglikelihood` is not χ²; it carries
  normalisation and, under marginalisation, the `|F_α|^{-1/2}` determinant.
- **`both` byte-identical to `deriv only`** — the post-build trap above.

In each case the wrong number sat in a plausible range and was caught only by an
independent cross-check, not by anything failing. That is the argument for the
assertions now embedded in the harness (`μ₀` reproduces `flatdata` to 1e-10;
linearity to 1e-8; `C` demonstrably moves).

## §145c — 🔴 the frozen-vs-true harness compared density AND geometry; §145a survives, §145b does not

Every number in §145a and §145b was scored against a "true kernel" reference
that differed from the frozen arms in **two** ways when only one was intended.

### The bug

`thecov_kernels --omega-m` (§145) changes exactly one thing: the
`comoving_radial_distance` call that turns the randoms' redshifts into comoving
POSITIONS. It does not touch the density — `nz_raw = (1/WEIGHT_FKP - 1)/fkp_p0`
is a comoving density in DESI's FIDUCIAL frame and is untouched by the cosmology
argument.

`windowed_gaussian_cov`'s true arm then passed `cosmo=None` to
`_shotnoise_ratio`, on a comment I wrote: *"the geometry already IS at this
cosmology, so applying it too would double-count exactly the effect being
measured."* The positions are; the density is not. So the true arm carried
fiducial-frame density against off-fiducial geometry, while the frozen+Tier-1
arm carried rescaled density against fiducial geometry — differing in **both**
terms.

Fixed by passing `cosmo=` to the true arm as well, so density is treated
identically and only the geometry varies. **One argument. No kernels are wrong;
nothing needed rebuilding.**

### How it hid

It scales with how much the density term matters:

```
                          <nP0>     D_J frozen->full, BEFORE fix -> AFTER fix
LRG2  (CV dominated)       3.67      0.062 -> 0.055      0.015 -> 0.009
QSO   (shot dominated)     0.165     0.191 -> 1.429      0.094 -> 0.179
```

On LRG2 it was a plausible-looking inflation and survived two changelog
sections. On QSO it was a factor of 7, which is what exposed it. **Testing first
on the tracer where the affected term is subdominant is what let it through** —
choose test cases by which term dominates, not by which is cheapest to run.

### Corrected numbers

D_J against true kernels, both arms now carrying the same density:

```
tracer  Omega_m   frozen   frozen+Tier1(sigma ratio)   frozen+full
LRG2      0.20    0.0153        1.07-1.10                 0.0092
LRG2      0.50    0.0363        0.88-0.92                 0.0049
QSO       0.20    0.0942        1.17-1.19                 0.1794
QSO       0.50    0.0943        0.82-0.88                 0.2054
```

**The frozen approximation is far better than §145b said.** D_J 0.015–0.094
across both tracers at these Ω_m, against the 0.062–0.109 recorded for LRG2 and
an Ω_m curve that ran to 0.535. Every entry in that curve is inflated by this
bug and should not be quoted; the growth-with-|ΔΩ_m| question it was built to
answer is reopened.

**§145a SURVIVES.** Tier 1 alone is worse than frozen in 4 of 4 cases — LRG2
1.10 against 1.03 at Ω_m 0.2, QSO 1.19 against 0.87. Correcting the shot-noise
half alone really is harmful, now measured against a correct reference. It stays
gated.

**§145b DOES NOT GENERALISE.** The cosmic-variance volume factor helps LRG2
(0.0153 → 0.0092, 0.0363 → 0.0049) and **hurts QSO** (0.0942 → 0.1794, 0.0943 →
0.2054). It is cosmic-variance-tracer specific. It stays gated, and the "D_J
favours it at both cosmologies" verdict in §145b applies only to LRG2.

What §145b measured on the kernel ARRAYS is untouched, since it never went
through this comparison: the CV-block ratio matching `V_fid/V_new` to 0.9%/2.2%
and being flat across all 38 k-bins, and the coupling-axis deformation (49/53/45
for LRG2, 93/105/83 for QSO).

### Where this leaves the axis

Both corrections stay off, which is where they already were, so **no production
behaviour changes**. The operating point is plain frozen kernels, and they cost
~0.09 in D_J at Ω_m 0.2–0.5 rather than the 0.1–0.5 §145b implied.

Still open: how the frozen residual grows toward the box edges. The five-point
Ω_m curve needs re-running with the fixed harness — local, minutes, no new
kernels.

### §145c addendum — the Ω_m curve, re-measured

The five-point LRG2 curve, with both arms carrying the same density. Everything
dropped 2–5× against the version §145b recorded:

```
Omega_m  |dOm|   frozen   equiv sigma   frozen+full    (S145b, inflated)
  0.10   0.215   0.0603      9.1%         0.0644            0.281
  0.20   0.115   0.0153      4.5%         0.0092            0.062
  0.35   0.035   0.0016      1.4%         0.0004            0.005
  0.50   0.185   0.0363      7.0%         0.0049            0.109
  0.80   0.485   0.2034     17.2%         0.0090            0.535
```

**This largely retires the cosmology axis as an emulator problem.** Frozen
kernels cost 1.4% near the fiducial and 17.2% at Ω_m = 0.8, against the 12–27%
§145b's numbers implied. Over the bulk of the box it is 4–7%, comparable to
§122's already-accepted density-axis residual of 1.4–13.7%.

⚠ **LRG2 only, and it does not transfer.** The two QSO points we have:

```
             Om=0.20            Om=0.50
LRG2 frozen  0.0153  ( 4.5%)    0.0363  ( 7.0%)
QSO  frozen  0.0942  (11.0%)    0.0943  (11.0%)
```

QSO is **3–6× worse at the same Ω_m**, and flat between the two rather than
growing. Consistent with the mechanism — QSO is shot-noise dominated
(`<nP0>` 0.165 against LRG2's 3.67), so the density and geometry terms weight
differently — but two points cannot say whether its curve is flat, offset, or
rises elsewhere. **Four tracers have no off-fiducial kernels at all.**

So the shape is one tracer's and the magnitude is another's, and they disagree by
a factor of several. `scripts/joblist_om_fill.tsv` adds BGS, LRG1 and LRG3 at
Ω_m = 0.20 and 0.50 — the three cheap ones, since cost scales with the comoving
box and BGS (z 0.1–0.4) is small despite carrying more randoms than LRG2. That
gives five tracers at fixed Ω_m spanning `<nP0>` 0.165 to 3.67. If the error
tracks `nP0` monotonically, LRG2 and QSO bracket everything and the rest
interpolate; if not, the axis needs per-tracer treatment, which is worth knowing
before any labels are generated.

**The full correction stays gated regardless.** On LRG2 it is dramatic at
Ω_m 0.8 (0.2034 → 0.0090, a factor of 23) and at 0.5, neutral at 0.2/0.35, and
slightly harmful at 0.1 — while on QSO it hurts at both. It helps where the box
shrinks and the tracer is cosmic-variance dominated, and those are not conditions
the emulator can detect at a design point.

### §145c addendum 2 — it scales with the VOLUME RATIO, not with n̄P₀

Four tracers at fixed Ω_m, all with kernels built at that cosmology:

```
tracer   <nP0>   z range   V/Vfid @0.2  @0.5   D_J frozen @0.2   @0.5    k @0.2  @0.5
BGS      2.216   0.1-0.4      1.108    0.862      0.0026       0.0059    0.22   0.31
LRG1     3.662   0.4-0.6      1.184    0.793      0.0116       0.0225    0.34   0.53
LRG2     3.668   0.6-0.8      1.250    0.747      0.0153       0.0363    0.24   0.57
QSO      0.165   0.8-2.1      1.432    0.657      0.0942       0.0943    0.50   0.80
LRG3       --    0.8-1.1      1.323    0.706         --           --
ELG2       --    1.1-1.6      1.414    0.663         --           --
```

`k = D_J / (V/V_fid − 1)²`.

### 🔴 The n̄P₀ story was wrong

§145b and §145c both attributed QSO's larger error to its being shot-noise
dominated (`<nP0>` 0.165 against LRG2's 3.67). **BGS falsifies that**: at
`<nP0>` 2.22 it is the BEST tracer by a wide margin — 0.0026 — beating LRG1 and
LRG2, which are DENSER at 3.66. The error does not order by density at all.

**It orders by the volume ratio, monotonically, at both Ω_m, with no
exceptions.** Which is what the mechanism actually implies: the kernels encode
the fiducial *geometry*, so the error is how much the geometry moved — and that
is set by the tracer's **z-range**, not its density. BGS (z 0.1–0.4) barely
moves; QSO (z 0.8–2.1) moves most.

`D_J ≈ k (ΔV/V)²` with k = 0.22–0.80, so roughly quadratic with a coefficient
varying ~3× across tracers.

### Why this matters more than the number

**The residual becomes predictable without building kernels.** `V(Ω_m)/V_fid` is
a two-line calculation from the z-range and the cosmology — no randoms, no
Perlmutter. So the frozen-kernel error can be estimated across the whole
training box from geometry alone, per tracer, instead of measured point by
point. The quadratic above is a first pass at that estimator; the ~3× spread in
k means it bounds rather than predicts, which is still enough to decide whether
a region of the box is usable.

It also retires the plan to fill in every tracer at every Ω_m. LRG3 (ΔV between
LRG2's and QSO's) and ELG2 (ΔV just below QSO's) are now *predictions* to check
rather than measurements to make, and the two of them would test the ordering at
the one place it is least constrained — between LRG2's 0.036 and QSO's 0.094.

### §145c addendum 3 — LRG3 measured: the ORDERING holds, `k` is not smooth

LRG3 was the prediction this section set up. Kernels built at Ω_m 0.20 and 0.50
(the 0.20 job hit its walltime at 36/38 kernels and was RESUMED, thecov's
`set_resume_file` doing exactly what it exists for).

```
              V/Vfid   predicted   measured   k = D_J/(dV/V)^2
LRG3  Om=0.20  1.323     0.036      0.0235         0.225
LRG3  Om=0.50  0.706     0.058      0.0463         0.536
```

**The volume ordering holds, 5/5 tracers.** At Ω_m 0.20: LRG2 0.0153 < LRG3
0.0235 < QSO 0.0942, monotone in ΔV with no exceptions; same at 0.50. The
geometry account of §145c addendum 2 stands.

**`k` is NOT smooth in ΔV, and the prediction above was wrong by 53% / 25%.**
It came from interpolating `k` linearly in ΔV between the LRG2 and QSO anchors.
LRG3 has a LARGER ΔV than LRG2 and a SMALLER `k`, landing on BGS's value — the
tracer with the smallest ΔV of all:

```
tracer   dV@0.2    k@0.2    k@0.5
BGS       0.108     0.22     0.31
LRG1      0.184     0.34     0.53
LRG2      0.250     0.24     0.57
LRG3      0.323     0.225    0.536
QSO       0.432     0.50     0.80
```

This section already said the ~3× spread in `k` means the law "bounds rather
than predicts". The interpolation was an addition beyond that and does not
survive. What survives is the bound — and note interpolated `k` errs HIGH on
both points, so it is conservative in the safe direction.

**The `frozen+full` question this section posed is answered, and the answer is
no.** It asked whether the correction's failure on QSO was the volume rescale
breaking down once ΔV grows large, with LRG3 as the direct test. LRG3 behaves
like LRG2, not like QSO — helping at Ω_m 0.50 (0.0463 → 0.0139, 3.3×) and mildly
hurting at 0.20 (0.0235 → 0.0273). The breakdown is not a smooth function of ΔV
either. **QSO is genuinely distinct rather than the far end of a trend**, which
is now the second diagnostic on which it stands alone.

ELG2 (ΔV 1.414/0.663, just below QSO's) with `k` bounded in [0.22, 0.50] gives
D_J ≈ 0.04–0.09 at Ω_m 0.20. A factor-2 band: enough to say ELG2 is not a
problem region, not enough to pin its coefficient.

⚠ All of the above is at N = 1.0. §150 measures the density axis and finds the
two interact, with a tracer-dependent SIGN — so none of these numbers transfers
across the N box.

### BGS is essentially exact

D_J 0.0026–0.0059, ~2% equivalent σ. Low-z bins barely move under cosmology, so
frozen kernels cost them nothing. Worth noting because BGS is anomalous on
nearly every OTHER diagnostic in this pipeline — worst Fisher D_J against DESI
(1.67), best under MCMC (0.235), longest τ, doubled seed spread, the only
σ(m)/σ_Fisher mover. Here it is the cleanest tracer of the four.

### The correction still fails on QSO alone

`frozen+full` helps BGS, LRG1 and LRG2 and hurts QSO (0.0942 → 0.1794 at
Ω_m 0.2, 0.0943 → 0.2054 at 0.5). Under the volume reading that is not a
density effect either: QSO has by far the largest ΔV, so the volume rescale
plausibly breaks down once the geometry change is large. LRG3 would test that
directly, sitting between LRG2 and QSO in ΔV. Both corrections stay gated.

## §151 — the generator could not build the production cell; `--windowed` was §149's worst corner

`generate_covar_data.py --windowed` set `windowed_cov` and nothing else.
`fourier_space.py` had no mention of `wmatrix`: `build_shapefit_likelihood`
takes one (`core.py:494`), but `run_fisher` did not accept it, the covar worker
did not forward it, and the task tuple did not carry it. So the generator's two
reachable arms were the two §149 measured worst:

```
  flag            covariance          derivatives     §149 cell        D_J
  (default)       unwindowed + SSC    bare            ours            1.448
  --windowed      thecov windowed     bare            windowed        1.572
  unreachable     thecov windowed     convolved       windowed_conv   0.828
```

The flag that reads as "use the good covariance" made labels **worse than the
default**, and neither arm was the one every validation number since §128a was
measured on. Not a degraded version of production — a different object, the one
whose covariance and derivatives describe different observables.

### The fix

- `window_matrix.fit_wmatrix(tracer_bin)` — the window on the fit grid, cached
  per PROCESS. It depends only on (tracer, fit grid), nothing about the design
  point, but `load_wmatrix` re-reads the window off disk and rebuilds the Hankel
  matrix every call. Callers previously got the output grid by building a
  throwaway likelihood and reading `observable.k[0]` off it; the grid is fixed
  by `_KLIM`, so it can be written down, which is what makes the cache possible.
  Mirrors `windowed_cov.bao_fit_wmatrix` on the BAO side (bao/§106).
- `run_fisher` gains `wmatrix=` and **raises unless it moves with
  `windowed_cov`**. `build_shapefit_likelihood` still allows the mixed cells —
  §149's crossing is built out of them — so the refusal lives on the path that
  emits labels, not in the library.
- `core.build_shapefit_likelihood` checks the window's out-grid against the fit
  grid bin for bin. A mismatch raises nowhere downstream: it convolves onto the
  wrong k and silently rescales σ. Same guard as `bao/core.py:2505`.
- The worker builds the window in-process rather than taking it in the task
  tuple. One per task would pay the build on every sample and pickle a Hankel
  matrix on top of it.
- The run log prints the arm. There is otherwise no record of which of §149's
  four cells a dataset is.

### Verified (LRG2, DESI fiducial, DR1 counts)

The worker's ten targets against `comparison_plots`' `windowed_conv` — the cell
every validation number is quoted on:

```
  max |relative difference|   1.1e-11     (all ten targets)
  cold worker -> warm         26.2 s -> 13.6 s   (the wmatrix cache)
```

and the labels do move, so the flag now reaches the builder:

```
  windowed / unwindowed   σ(q_iso) 1.115   σ(q_ap) 1.066
                          σ(f σ_r) 1.006   σ(m)    0.930
                          ρ 0.85-1.41
```

`run_fisher` refuses both mixed cells; `tests/shapefit` 12 passed.

### 🔴 What this does NOT fix

`--windowed` has changed meaning. Any dataset generated with the old flag is the
1.572 cell and should be regenerated, not relabelled.

And threading the window does not touch either scaling axis. N_tracers still
arrives through `core`'s `n_factor=_nz_scale_factor(...)` into
`windowed_gaussian_cov` (§122's block rescale, terms 9–13 × r and 14 × r²), and
the cosmology axis still does not arrive at all — the kernels stay frozen at the
fiducial, both correction tiers gated (§145a, §145c). §150's interaction is
unaffected. This was the piece with no open physics question; the open ones are
still open.

## §152 — the cosmology axis, re-scored on what the labels carry

§145c and §150 both came from a script that was never committed, so neither was
reproducible. `shapefit/frozen_kernel_check.py` is that harness, and it differs
from the lost one in two ways: it scores the TARGET covariance the ten emulator
targets reconstruct (σ_i, ρ_ij in polar form *is* a symmetric 4×4), and it runs
in §149's production cell — both `windowed_cov` and `wmatrix` — which nothing
could do before §151.

### The N = 1.0 sweep

Five tracers; ELG2 has no off-fiducial kernels and stays unmeasured.

```
tracer  Om     D_J data  D_J tgt   §145c   max|sig-1|   frozen+full (tgt)
BGS    0.20     0.0856   0.00293   0.0026     2.49%        0.00201  helps
LRG1   0.20     1.3559   0.01181   0.0116     4.71%        0.00359  helps
LRG2   0.20     2.4067   0.01538   0.0153     5.67%        0.00631  helps
LRG3   0.20     2.7541   0.02718   0.0235     7.45%        0.01968  helps
QSO    0.20     2.7394   0.05674   0.0942    10.78%        0.16122  HURTS 2.8x
BGS    0.50     0.2213   0.00360   0.0059     2.38%        0.00456  hurts
LRG1   0.50     2.7207   0.01495   0.0225     4.85%        0.00541  helps
LRG2   0.50     5.1871   0.01975   0.0363     5.74%        0.00964  helps
LRG3   0.50     6.2270   0.02428   0.0463     5.92%        0.02465  flat
QSO    0.50     5.1773   0.14703   0.0943    18.63%        0.22513  HURTS 1.5x
```

**§145c is confirmed at Ω_m 0.20 and diverges at 0.50.** LRG2 reproduces to
three significant figures (0.01538 against 0.0153), LRG1 to 2%. At Ω_m 0.50
every non-QSO tracer sits at ~0.55× §145c's value, and QSO disagrees in both
directions. The production window cell explains ~27% of the LRG2 gap and
essentially none of QSO's (below); the remainder is not recoverable, because the
script that produced §145c does not exist.

**Measured σ replaces inferred σ.** 2.4–7.5% on BGS/LRG1/LRG2/LRG3 at both
Ω_m — comparable to the density axis's accepted residual. QSO is 10.8% and
18.6%, and is the only tracer where the cosmology axis is a large effect.

**The volume ordering survives the production cell, 5/5 at both Ω_m.** BGS <
LRG1 < LRG2 < LRG3 < QSO, monotone in ΔV. §145c's geometry account holds where
it was measured.

**Both corrections stay gated**, now in target space: `frozen+full` helps four
of five at Ω_m 0.20 but fails on QSO by 2.8×, and at the sparse corners it
reverses on LRG2 as well (below).

### §150's corners, confirmed and slightly worse

```
tracer  n_factor  Om    D_J tgt   max|sig-1|   §150 D_J
LRG2      1.00   0.20   0.01538      5.67%      0.0153
LRG2      0.35   0.20   0.00575      4.69%      0.0032    2.7x BETTER
LRG2      1.00   0.50   0.01975      5.74%      0.0363
LRG2      0.35   0.50   0.00512      2.90%      0.0080    3.9x BETTER
QSO       1.00   0.20   0.05674     10.78%      0.0942
QSO       0.28   0.20   0.13131     14.21%      0.1810    2.3x WORSE
QSO       1.00   0.50   0.14703     18.63%      0.0943
QSO       0.28   0.50   0.20961     21.39%      0.2235    1.4x WORSE
```

The tracer-dependent sign holds: LRG2's frozen error nearly halves at its sparse
edge, QSO's grows. **The worst corner in the whole budget reproduces at D_J
0.2096 against §150's 0.2235, and its MEASURED σ error is 21.4%, not the ~18%
§150 inferred.** `frozen+full` hurts LRG2 at n = 0.35 (0.00575 → 0.01679) where
it helps at N = 1.0, which is §150's second reason for the gate, confirmed.

### The D_J → σ inversion is analysis-dependent, and §150 was right about it

`11af230` retracted the BAO harness's `sqrt(D_J/2)` as wrong by 20–100×, and
§150's k = 4 inversion of `D_J = ½k(c²+1/c²−2)` looked like it rested on the
same uniformity assumption. Against measured σ on these rows it does not:

```
              inferred    measured    ratio
BGS  0.20        1.9%        2.49%     1.30
LRG2 0.20        4.4%        5.67%     1.29
LRG3 0.20        5.8%        7.45%     1.28
QSO  0.50       13.6%       18.63%     1.37
```

Low by a stable ~1.3×: a rule of thumb needing a correction factor, not a broken
identity. It fails on BAO and holds here because of the COMPRESSION — shapefit's
4×4 carries `m` and `f σ_r`, which sample the directions the frozen-kernel error
lives in, where BAO's 2×2 dilations are nearly blind to them. Both pipelines'
verdicts on the inversion are correct for their own grid. Report measured σ
regardless; the point is that §150's numbers do not need retracting.

### The two pipelines disagree in the SAME metric

```
LRG2, Om 0.20, target D_J        frozen    frozen+full
  BAO      (kmax 0.30, 2x2)     0.00059      0.01335   correction HURTS 22x
  shapefit (kmax 0.20, 4x4)     0.01538      0.00631   correction HELPS 2.4x
```

Same tracer, same Ω_m, same `windowed_gaussian_cov` — shapefit calls bao's by
path. So the disagreement is not a metric artifact and not a bug: it is the
grid and the compression. shapefit's frozen error is 26× BAO's in target space
because its targets read the covariance's k-structure. **The machinery is
shared; the error budget is not transferable in either direction.** No number
from one analysis's cosmology axis may be quoted for the other.

### The window cell is not the explanation for the Ω_m 0.50 gap

Frozen vs true, target D_J, run in both cells:

```
tracer   Om   windowed_conv   windowed
LRG2   0.20      0.01538       0.01694
LRG2   0.50      0.01975       0.02508
QSO    0.20      0.05674       0.05765
QSO    0.50      0.14703       0.14542
```

Threading the window improves the cosmology-axis error by 27% at LRG2 Ω_m 0.50
and by under 3% everywhere else. Real but small, and nowhere near the 1.84×
needed to reach §145c's 0.0363.

### ~~🔴 Non-positive-definite covariances inside the box~~ RETRACTED (bao/§107)

**This section was wrong and is retracted.** The covariance that reaches the
likelihood is positive definite at every point checked, with healthy
conditioning:

```
LRG2 Om=0.20  frozen  min eig +2.174e+02  cond 1.18e+06  PD
LRG2 Om=0.20  true    min eig +3.204e+02  cond 6.96e+05  PD
LRG2 Om=0.50  frozen  min eig +1.653e+02  cond 9.17e+04  PD
LRG2 Om=0.50  true    min eig +1.191e+02  cond 1.49e+05  PD
```

`windowed_cov.py` already says why, and I did not read it before raising the
alarm: thecov's own health check runs on the FULL KERNEL GRID, before
symmetrising and before the fit-grid slice, and it is the slice that clears the
negative eigenvalues -- the padding bins below `fit_kmin` are load-bearing for
positive-definiteness, not only for §110's miscounted bin. The warning is
expected and describes neither the matrix that is symmetrised nor the one that
is sliced.

The observation that survives is only the one about the box: Ω_m is not an
emulator input and its induced median is 0.534, so Ω_m 0.50 is near the CENTRE
of the design box rather than at an edge. That remains a reason to measure
there. It is not a reason to distrust the covariance.

The original text follows.

### Non-positive-definite covariances inside the box

Seven `not positive definite` warnings fired during the N = 1.0 sweep, none in
the sparse runs. Isolated to LRG2 at Ω_m 0.50 in the cell diagnostic, where both
arms warn, with negative eigenvalues carrying imaginary parts — the assembled
matrix is not symmetric to begin with (bao/`8512be5`: "symmetrising is not what
makes the covariance PD -- the slice is").

The runs completed and the numbers are sane, so this is not blocking, but Ω_m
0.50 is not an edge case: **Ω_m is not an emulator input** — the box samples
(ω_cdm, ω_b, h, ln10A_s, n_s) and Ω_m falls out — and its induced median is
**0.534**, with only 32% of surviving draws inside the swept [0.20, 0.50] and
21% above 0.8. A covariance that warns at 0.50 warns near the CENTRE of the
design box. This needs a verdict before labels.

### What is still unmeasured

ELG2 on this axis at all (no off-fiducial kernels). Everything above holds Ω_m
fixed while the box varies it jointly with h; and for `base_w_wa` the geometry
error is not parameterised by Ω_m at all — `thecov_kernels` clones `omega_cdm`
only, and sampled (w0, wa) move the LRG2 shell volume over 0.31–1.66 at the
fiducial Ω_m, wider than the entire Ω_m sweep.

## §154 — the first two-axis ground truth: §150's corner numbers are optimistic

The LRG2 joint kernel (n 0.35, Ω_m 0.50) is local, so bao/§107's fourth branch has
something to load and the corner can be scored against kernels built at BOTH
axes rather than against a rescaled stand-in.

```
LRG2, n_factor 0.35, Omega_m 0.50, reference = joint kernels
  arm            D_J data   D_J tgt  max|sig-1|  max|drho|   sigma ratios
  frozen           5.0531    0.01687     5.22%     0.0272   0.973 0.959 0.951 0.948
  frozen+full      4.2001    0.04778     9.69%     0.0212   0.903 0.928 0.936 0.935
  true             0.1595    0.00488     2.71%     0.0043   0.974 0.975 0.973 0.976
```

### §122's rescale survives off-fiducial geometry

`true` is what every previous corner measurement used AS ground truth: kernels
at the right geometry, with the density reached by §122's block rescale. Scored
against kernels actually built at that density it costs **D_J 0.00488 and 2.71%
in σ** — against `frozen`'s 5.05 on the data covariance, the rescale lands 32×
closer than freezing does.

**So the answer to the open question is yes.** The block algebra does not fall
apart when the geometry it is rescaling belongs to another universe. This is the
gap §122 could not close (it swept density at the fiducial) and §145c could not
close (it swept cosmology at DR1 density), and it closes in the favourable
direction.

The residual is nearly a pure normalisation — σ ratios 0.9737/0.9752/0.9729/
0.9761, a scalar 2.6% — not a shape distortion.

### But it means every corner number so far is understated

§152 measured this corner at D_J 0.00512 and 2.90% σ, against `true`. Against
the real ground truth it is **0.01687 and 5.22%**: 3.3× larger in D_J, 1.8×
larger in σ.

The direction is not an accident. `frozen` and `true` share the same block
rescale, so its error partly cancels between them, and scoring one against the
other hides it. Every frozen-kernel number in §145c, §150 and §152 is on that
comparison, at N = 1.0 as well as at the corners — at N = 1.0 the rescale is the
identity, so those are unaffected, but **every off-N number is optimistic by
something like this factor.**

`frozen+full` degrades against the real truth as well (0.01687 → 0.04778), so
the gate survives its first honest test.

### What this does NOT license

QSO. §152 put QSO's corner (n 0.28, Ω_m 0.50) at 21.4% σ against a rescaled
truth, and the same understatement plausibly applies — but QSO's joint kernel
does not exist yet, and QSO is precisely the tracer where the rescale behaves
differently in sign (§150). Scaling LRG2's 1.8× onto QSO is the exact
extrapolation §150 exists to forbid. It stays a projection until the kernel is
built.

### Harness

`--joint` adds bao/§107's branch as a fourth arm and makes it the reference; `true`
then becomes a scored approximation rather than the yardstick. A first run of
this reported `true` at D_J_tgt 0.00000, which was a reporting bug in this
commit's own diff — the target-space term still named `res['true']` after the
reference became configurable, so that column scored `true` against itself. The
data-space column was already correct, and disagreed with it, which is what
exposed it.

## §155 — the Ω_m curve, measured: at high Ω_m the error moves out of σ and into ρ

LRG2's five-point curve re-run in the production cell with σ MEASURED rather
than inferred. N = 1.0, so `true` is exact ground truth here — §154's yardstick
bias applies only off-N, where a density rescale separates the arms.

```
Omega_m   D_J tgt   max|sig-1|   max|drho|   frozen+full   (§145c recorded)
  0.10    0.08492     14.38%       0.0134      0.02878        0.0603  "9.1%"
  0.20    0.01538      5.67%       0.0092      0.00631        0.0153  "4.5%"
  0.35    0.00158      1.81%       0.0033      0.00060        0.0016  "1.4%"
  0.50    0.01975      5.74%       0.0301      0.00964        0.0363  "7.0%"
  0.80    0.06994      5.15%       0.1416      0.05281        0.2034 "17.2%"
```

### Ω_m 0.80 is not a σ problem, it is a ρ problem

§145c put Ω_m 0.80 at D_J 0.2034 and, through the k = 4 inversion, at 17.2%
equivalent σ. **Measured, σ there is 5.15%** — no worse than Ω_m 0.20 or 0.50.
What is wrong at 0.80 is the CORRELATIONS: `max|Δρ|` 0.1416, an order of
magnitude above every other point on the curve (0.003–0.030).

So the frozen-kernel error does not simply grow with |ΔΩ_m|. It MIGRATES: near
the fiducial it sits in the diagonal, and far above it sits in the off-diagonal
structure. σ flattens out while ρ runs away.

This also bounds §152's rehabilitation of the k = 4 inversion. That calibration
— low by a stable ~1.3× — was measured on rows where the error is σ-dominated.
At Ω_m 0.80 the same inversion reads 17.2% against a measured 5.15%, because
D_J is picking up a ρ error it then reports in σ's units. **The inversion is
usable where the error lives in the diagonal and misleading where it does not**,
and nothing in D_J alone says which regime you are in. Report both columns.

ρ is not a lesser target: six of the ten shapefit labels are correlations.

### Ω_m 0.10 is the worst σ point on the curve

14.38%, against §145c's recorded 9.1%. The curve is not symmetric in ΔV —
the large-volume side costs more in σ than the small-volume side.

### The recorded curve is superseded

Ω_m 0.20 and 0.35 reproduce almost exactly (0.01538 vs 0.0153; 0.00158 vs
0.0016). The other three do not, and not by a consistent factor — 0.10 comes
out 1.4× HIGHER, 0.50 0.54× lower, 0.80 0.34× lower. The production window cell
accounts for ~27% at Ω_m 0.50 and little elsewhere, so most of it is
unexplained and, with §145c's script gone, unexplainable. This harness is
committed, self-tests to an exact null, and reproduces the two points nearest
the fiducial; its numbers are the reference from here.

### Standing on the cosmology axis, LRG2

σ is 1.8–5.7% over Ω_m 0.20–0.80 and 14.4% at 0.10. That is a better position
than §145c's curve implied at the top end and a worse one at the bottom. The
open exposure at high Ω_m — where the box's median 0.534 and its top 21% live —
is the correlation structure, which no measurement before this one looked at.

## §156 — BGS: ρ carries the cosmology axis on both tracers, but its size does not transfer. §155's "migration" is retracted

BGS was chosen as the sharpest test of §155 because it is the least like LRG2 on
this axis: the smallest ΔV of any shapefit bin, and the tracer §145c called
essentially exact (D_J 0.0026–0.0059). Four Ω_m from one pass, `frozen` arm,
scored against kernels built at that Ω_m:

```
Omega_m   D_J tgt   max|sig-1|   max|drho|      LRG2 |drho| (§155)
  0.20    0.00293      2.49%       0.0079            0.0092
  0.50    0.00360      2.38%       0.0099            0.0301
  0.80    0.00605      2.60%       0.0105            0.1416
  0.95    0.02232      2.44%       0.0341              --
```

**σ does not move at all: 2.38–2.60% across Ω_m 0.20–0.95.** Everything in
`D_J tgt`'s 7.6× growth is ρ.

### 🔴 Retraction: nothing migrates

§155 said "the error does not simply grow with |ΔΩ_m| — it MIGRATES; near the
fiducial it sits in the diagonal, far above it sits in the correlation
structure." That is wrong, and BGS shows why.

Both tracers have **flat σ above the fiducial** — BGS 2.38–2.60%, LRG2
5.67/5.74/5.15 — and **monotonically growing ρ**, over the whole range. Nothing
transfers from one to the other; σ and ρ simply have different Ω_m dependences,
σ nearly flat above the fiducial (steep only BELOW it: LRG2 is 14.38% at
Ω_m 0.10) and ρ steadily growing. §155 read a two-point contrast on a single
tracer — LRG2's 0.50 → 0.80 leg, where σ fell 5.74% → 5.15% while ρ rose
0.0301 → 0.1416 — as a transfer of error between them. With a second tracer it
is plainly two independent trends, one of which is much larger on LRG2.

What survives §155 unchanged: the k = 4 inversion of `D_J` is misleading here
(it reads Ω_m 0.80 as 17.2% σ against a measured 5.15%), and ρ is where the
cosmology axis lives. The mechanism named for it does not survive.

### Generic in structure, tracer-dependent in size

ρ carrying the Ω_m dependence holds on both tracers. The AMPLITUDE does not: at
Ω_m 0.80, BGS is 0.0105 against LRG2's 0.1416, **13× apart**.

ΔV is the obvious candidate — BGS has the smallest of any shapefit bin — but BGS
differs from LRG2 in z-range, density and n̄P₀ (2.37 vs 3.88) as well, and two
tracers cannot separate those. **LRG3 is the test**: largest ΔV outside QSO, so
under the ΔV reading it should land above LRG2. If it does not, the ΔV account
goes the way §145c's volume law went when §150 checked it off-axis.

### The gated correction, and another cross-grid disagreement

```
Omega_m    frozen sigma -> frozen+full     frozen |drho| -> frozen+full
  0.20        2.49%  ->  1.96%                0.0079 -> 0.0087
  0.50        2.38%  ->  3.36%                0.0099 -> 0.0126
  0.80        2.60%  ->  6.86%                0.0105 -> 0.0268
  0.95        2.44%  ->  7.64%                0.0341 -> 0.0593
```

On BGS the correction makes BOTH σ and ρ worse at every Ω_m except 0.20, and
increasingly so with Ω_m — 3× on σ by 0.95. That is the OPPOSITE of bao/§108,
where on LRG1 the correction crosses over and starts helping above Ω_m 0.65. The
same gated code, on the same axis, disagrees in sign between the two grids
(§152's rule again). The gate holds on both readings.

## §157 — the density axis alone, in the label metric

The N axis had two numbers and neither was the one production carries. §122
measured the block rescale on the covariance DIAGONAL (1.4–13.7%); §154 measured
it on OFF-fiducial geometry (2.71% in σ, at Ω_m 0.50). Nobody had scored it in
the label metric at the fiducial cosmology, which is the cell the generator
actually sits in when only `N_tracers` moves.

`density_rescale_check.py` does that: production's rescale (fiducial n = 1.0
kernels, blocks 9–13 × r, block 14 × r²) against kernels genuinely BUILT at that
density (`frame_fixed=False`), both at the DESI fiducial cosmology so the
geometry is identical on the two sides and only the density treatment differs.

```
LRG2, fiducial cosmology
n_factor   D_J data   D_J tgt   max|sig-1|   max|drho|   sigma ratios (rescaled/built)
    0.35     0.1306   0.00613      2.97%      0.0024     0.973 0.971 0.970 0.976
    1.50     0.0777   0.00036      0.81%      0.0011     1.007 1.008 1.007 1.005
```

**The §122 block algebra costs 0.8–3.0% in σ across LRG2's entire design box**
(n 0.35–1.5 is its full `tracers.yaml` range). That is the number production
carries on the N axis.

**Asymmetric, in the safe direction.** Sparse costs 3.0% and dense 0.8%; the
rescale slightly UNDERestimates σ when sparse (ratios ~0.97) and overestimates
when dense. Sparse is where the shot-noise blocks dominate and `r` does the most
work, so that is where the approximation is most stretched — as expected.

**Mostly diagonal.** |Δρ| is 0.0011–0.0024, an order of magnitude below the ρ
excursions the cosmology axis produces (§156). Unlike Ω_m, the density axis
barely disturbs the correlation structure.

### It reconciles the two existing numbers

§122's 1.4–13.7% is the covariance diagonal; this is the same approximation seen
through the Fisher compression, which is ~4× more forgiving — the same ordering
the two D_J columns show everywhere else (§152).

More useful: §154 measured 2.71% for the rescale at n = 0.35 on Ω_m 0.50
geometry, and this measures **2.97% for the same n at the fiducial**. Those are
essentially equal. **So the rescale does not degrade when the geometry it is
rescaling belongs to another universe** — it costs ~3% either way. §154 inferred
that from a single off-fiducial point; this is the controlled comparison.

### Scope

LRG2 only. It is the sole tracer with off-density kernels on the corrected
kmin = 0.01 grid (n0.35 and n1.5); the rest of the multi-N sweep predates §110
and `validate_kernel_grid` refuses it.

**🔴 The BAO tree has NO off-density kernels on its grid at all**, so the BAO
density axis is validated only by borrowing this number — which §152 established
does not transfer between the analyses. Two rows at `kmax 0.3` (LRG2 at n 0.35
and 1.5, fiducial cosmology) would close it.

## §158 — the density rescale drawn element by element (shared figure, bao/§115)

§157 scored the rescale in the label metric; this is the same comparison
resolved per matrix element rather than collapsed to a D_J.
`plotting/frozen_kernel.figure_cov_matrix` is shared, so the full write-up —
including the circularity it exists to avoid, and why the 1e−3 correlation floor
is where it is — is in **bao/CHANGELOG §115** and is not repeated here.

The shapefit number, LRG2 at n = 0.35, fiducial cosmology:

```
  COVARIANCE   median −8.14%,  98.3% of cells within ±20%
  CORRELATION  median Δρ −0.00024,  max |Δρ| 0.0255
```

Consistent with the BAO grid (−7.42% / −0.00017 at the same tracer and density)
despite different kmax (0.2 vs 0.30) and a different fit. The conclusion is the
same on both grids: the (1, r, r²) block factors reproduce the window's coupling
STRUCTURE almost exactly and miss its AMPLITUDE by 7–13%.

⚠ shapefit has density kernels for LRG2 ONLY. The per-tracer spread that bao
/§115 reports (ELG2 −12.7%, BGS −6.9%) cannot be checked here until the other
five are generated.

```
cd shapefit && python plot_frozen_kernel.py --figure covmatrix \
    --cov-tracer LRG2 --cov-n-factor 0.35 --cov-quantity corr
```

## §159 — z_eff is a fiducial-frame catalogue quantity: it moves with N_tracers, not with cosmology (both pipelines)

**CORRECTION of §42** (its "and on cosmology" half) and of bao/§18's framing of
z_eff as "derived from n(z) combined with the cosmology being evaluated". The
N_tracers dependence §42 and bao/§37 introduced stands.

### The argument

DESI 2024 III Eq. (2.1) computes z_eff from the catalogue: the weighted random
density n_ran(z) = S1·w_FKP/V, with w_FKP = 1/(1 + NX·P0), integrated over r²dr.
Every input is a fiducial-frame quantity:

- **NX** — checked directly on the DR1 clustering catalogues. NX takes one value
  per (0.01 z-bin, NTILE), so NX(z) = n(z)·C(NTILE) with C z-independent to
  1e-16. Scanning Omega_m for the cosmology that makes NX·dV/counts flat in z,
  each tracer's best-matching weight lands on the fiducial:

  ```
  tracer  weight                 flattest Om   rms@fid   rms@0.25  rms@0.40
  BGS     WEIGHT_COMP*ZFAIL      0.315         7.1e-4    1.3e-2    1.6e-2
  LRG     WEIGHT_COMP            0.310         2.7e-3    2.0e-2    2.4e-2
  ELG     unweighted/WEIGHT      0.305-0.315   4-7e-3    1.5-1.9e-2 1.9-2.0e-2
  QSO     WEIGHT                 0.320         1.7e-2    2.9e-2    2.6e-2
  ```

  BGS reconstructs below Poisson noise, i.e. NX was built from those counts over
  fiducial shells. Randoms inherit NX exactly (BGS/LRG/QSO NGC: 100% match to the
  data NX in the same bin).
- **S1** is a sum of random weights; **r** is DESI's fiducial distance
  (2411.12020: "for the calculation of the distance-redshift relation ... we use
  a fiducial flat ΛCDM").

The forecast holds the OBSERVED n(z) fixed across the design box (slice
fractions, NX, N). A universe at another cosmology, observed with that n(z),
hands DESI the same catalogue, so DESI reports the same z_eff. The FKP weight is
not linear in density, so a survey with a different N reports a different one.

### What was wrong

```
                          theta dependence   N dependence
correct                   none               yes
bao fourier + config      none               NONE   <- both generators pinned tracers.yaml
shapefit covar + mean     SPURIOUS (~1%)     yes    <- V_bin from the sampled cosmology
```

The bao row corrects a belief the docs carried: `tracers.yaml` and
bao/README said the Fourier path derives z_eff. Its generator never did —
`generate_covar_data.py` defaulted `--z-eff` to the yaml value and
`util.get_pipeline`'s fourier ground truth pinned it too — so both BAO frames
froze z_eff at DR1's density across the whole N axis.

`_desi_z_eff_from_nz` built V_bin from the sampled cosmology while its S1 and NX
are fiducial-frame, mixing frames. That was the entire theta dependence.

### Changes

- `bao/core.py::_desi_z_eff_from_nz(tracer, n_tracers, data_release)` — no
  cosmology or area argument. Shell volumes from `_fid_shell_chi3` (DESI()
  exactly; the sky fraction cancels). Callers updated: `_compute_z_eff_from_nz`,
  `shapefit/core._fs_compute_z_eff`, `shapefit/benchmark_desi.py`.
- `bao/generate_covar_data.py` — `--z-eff` defaults to None (derive) in both
  spaces, and now pins in config space too.
- `bao/config_space.XiSigmaGenerator.sigma_triplet(z_eff=None)` — derives
  z_eff(N) with the same function. The bundle window stays (survey geometry).
  The DESI-comparison paths (`bundle_fisher_sigmas` et al., at DR1 against DESI's
  data vector) keep DESI's published z_eff.
- `util.get_pipeline` bao fourier — no longer pins z_eff.
- `tracers.yaml` / `bao/README.md` — `z_eff` documented as DESI's published
  reference, not an input.

At DR1 density the derivation reproduces the published z_eff to ≤0.12% (BGS
+0.12%, LRG1 −0.08%, LRG2 −0.02%, LRG3_ELG1 −0.08%, ELG2 −0.02%, QSO −0.04%;
LRG3 0.91845 vs 0.9185).

### Measured label shift, OLD → NEW

Production code on both arms, z_eff passed explicitly so the redshift is the
only difference. Six tracers × {fid, N box low/high, Om 0.2/0.5, two corners}.
Worst |shift| over that grid:

```
bao fourier     sigma_DH 0.52%  sigma_DM 0.56%  sigma_DV 0.28%  rho 1e-4
bao config      sigma_DH 0.54%  sigma_DM 0.56%  sigma_DV 0.28%  rho 1e-4
shapefit mean   f_sigmar 0.45%  qiso 0.06%  qap 0.03%  m 0.001%
shapefit covar  sigma_f_sigmar 0.29%  sigma_m 0.24%  sigma_qiso/qap 0.17%  rho 0.0014
```

- BAO: all of the shift is along N, largest at the low-N edge of the two bins
  that straddle n̄P ~ 1 (LRG3_ELG1 z_eff −0.73% → σ_DH +0.5%, σ_DM −0.55%; ELG2
  −0.67%). LRG1/LRG2/QSO ≤0.1%. The two frames move together to ~0.03%.
- shapefit: all of the shift is along theta; nothing moves at the fiducial
  cosmology (old and new z_eff equal to 1e-7), so the covar run was measured at
  Om 0.2/0.5 only (the fiducial and N-edge points are identical by
  construction; the fiducial one was run and confirmed). Largest for the
  wide/sparse QSO bin (z_eff ±1% at Om 0.2/0.5 → mean f_sigmar ∓0.3-0.45%,
  sigma_f_sigmar ∓0.2-0.3%), then BGS (sigma_qap −0.17%, rho ≤0.0014). The other
  four bins move ≤0.05%.

Every shift is sub-percent and below the emulator's median error, but it is a
label change: datasets generated before this are in the old convention.

### Consequence outside this repo

bedcosmo evaluates the BAO mean D/r_d at `desi_data.csv`'s fixed z for every N
(`experiment.py`). The σ labels now describe D/r_d at z_eff(N). The mismatch is
≤0.73% in z_eff inside the box; closing it means bedcosmo evaluating the mean at
z_eff(N) as well.

One-off measurement scripts (`nx_frame_check.py`, `nx_ran_inherit.py`,
`zeff_sigma_shift.py`) were not committed.

## §160 — one sampled-cosmology CLASS setup per generator sample, not 13 (2026-09-17)

The same defect as bao/§126, still present here after bao's fix (#41):
`build_shapefit_likelihood` built the `ShapeFitPowerSpectrumTemplate` with
`fiducial=("DESI", theta_cosmo)`. desilike re-runs a template's `initialize()`
each time a theory adopts it, and `get_cosmo` turns a tuple into a NEW
`Cosmology`, so the sampled cosmology's CLASS run was repeated for identical
parameters. The fix is the same: pass the `cosmo` instance the function
already builds for z_eff and the footprint.

Measured through the production covar worker
(`fourier_space._worker_run_fisher_targets`, `--windowed`, one BLAS thread,
12 workers in parallel on the box), all six DR1 tracers × the eight
`regress_sigmas.COSMO_GRID` points (fid, Ω_cdm/h/A_s edges, w0wa, N×0.55/1.45).
`ClassEngine._set_classy` calls per sample, all cosmologies:

```
                     first sample (incl. window + kernels)   later samples
before                 45 CLASS setups, 58-76 s              39, 39-53 s
after                   9 CLASS setups, 28-46 s               3, 13-17 s
```

Warm speedup 3.0× median (2.5-3.6×). The mean worker is untouched: its
extractor's fiducial is the fixed DESI cosmology and CLASS runs per call by
design.

**Labels unchanged.** 48 rows × 10 targets: BGS, LRG1 and LRG2 identical
between arms on the first run; LRG3, ELG2 and QSO differed by ≤2.5e-10
absolute. That difference is pre-existing run-to-run nondeterminism, not this
change: rerunning those three tracers on both arms, before≡after exactly on all
24 rows, while the SAME arm differed from its own first run by up to 2.5e-10
(before on LRG3, after on ELG2 and QSO). Existing datasets stay valid.

The residual nondeterminism survives one-BLAS-thread pinning (§99's fix). Its
source was not chased here — it is six orders of magnitude below the emulator's error — but it
means an exact-equality compare of windowed labels needs a same-arm rerun as its
control.

Also corrected here: three comments still said z_eff depends on the sampled
cosmology (`_worker_run_mean_targets`, `generate_mean_data.py`'s docstring, the
z_eff block in `build_shapefit_likelihood`). §159 made it a fiducial-frame
quantity that moves with N_tracers only; the code already did that.

## §161 — the fixed-DESI-fiducial-template analysis, optional; labels keep the template at θ (2026-09-17)

DESI analyses every universe with its own fiducial ShapeFit template. Our covar
labels instead put the template at the sampled cosmology θ, so (qiso, qap) = 1
and dm = 0 by construction and σ is the curvature there. bao/§127 built the BAO
version of this comparison and kept template-at-θ; this is the full-shape
counterpart, and it keeps the same default for a DIFFERENT reason.

`fourier_space.fixed_template_fisher`, CLI `generate_covar_data.py
--fixed-template` (off by default, needs `--windowed`). The mechanism is in that
function's docstring and is not repeated here.

### Measured

Both conventions at the same design points, in the production cell (windowed
covariance + convolved derivatives): `run_fisher` for the labels,
`fixed_template_fisher` for DESI's convention, and the mean worker for the
values the fit's bias is measured against. The grid was set in `omega_cdm`
(0.0888, 0.1115, 0.1200, 0.1564, 0.2244) at the fiducial h and omega_b, which is
Ω_m 0.246, 0.296, 0.315 (fiducial), 0.395, 0.545 -- READ FROM THE COSMOLOGY, not
from (ω_cdm + ω_b)/h², which is 0.0014 low because it drops the 0.06 eV
neutrino. Ratios are fixed-template / labels; LRG2, N at DR1:

```
  Om    s_qiso  s_qap   s_fsr    s_m   max|drho|  chi2   bias_fsr  bias_m
0.246    1.474  1.475   1.112   1.102    0.170    7.64     0.146    0.101
0.296    1.099  1.096   1.028   0.961    0.030    0.29     0.035    0.018
0.315    1.000  1.000   1.000   1.000    0.000   ~1e-18    0.000    0.000
0.395    0.860  0.912   1.228   0.934    0.288    1.01    -0.086   -0.076
0.545    0.677  0.771   1.637   0.894    0.426    2.66    -0.189   -0.081
```

Four facts, which hold on BGS and ELG2 too (same grid, run at the time):

- **σ moves by up to ~2x, in OPPOSITE directions per parameter.** σ(qiso) runs
  1.47 at the low end down to 0.68 at the high end while σ(f_sigmar) goes the
  other way (1.64). No single rescaling absorbs that, which is what makes this
  a choice rather than a normalisation.
- **ρ moves by up to 0.68** (BGS, Ω_m 0.545), which the tanh-bounded ρ targets
  feel directly.
- **The compressed parameters are biased** against the mean pipeline's own
  definition -- up to 22% in f_sigmar, 0.10 in m -- growing smoothly with
  |θ − θ_fid|. ShapeFit compression error, not a fit failure.
- **All of it vanishes at the fiducial and along the ENTIRE N axis** (1.000,
  χ²_min ~1e-18). This is a cosmology-axis effect only.

### Why the labels keep the template at θ — NOT bao/§127's reason

In bao/§127 the fixed template could not fit at all below Ω_m ≈ 0.15 (χ²_min
10²-10⁸) and stopped detecting the BAO above ≈ 0.5, where σ saturated at the α
box. **Here it never breaks**: χ²_min never exceeds 9.8 over Ω_m ∈ [0.246,
0.545] and the fit never touches a bound, because `m` absorbs the shape
difference.

So only the second argument stands: bedcosmo samples the whole prior, the
template-at-θ labels stay smooth over it, and fixed-template labels would track
the compression's degradation away from where DESI validated it. That is a
weaker case than BAO's, and worth re-opening if the emulator's purpose is ever
restated as "the error DESI's pipeline would report" rather than "the
information the survey carries".

⚠ **Open:** the mean labels are referenced to the FIXED fiducial while the covar
labels are curvatures at θ, so the two halves of one Gaussian use different
conventions. The fixed-template convention removes that by construction, at the
cost of the σ swings above. Measured, not resolved.

### Two traps, both live

**desilike leaves an unpassed parameter at whatever the previous call left it
at.** A perturbation test that pins only the parameter under test walks its own
base point, and every parameter looks nonlinear. Pin every varied parameter on
every call -- `tests/shapefit/test_fixed_fiducial_template.py` does, and the six
nuisances marginalized in closed form are linear to 5e-13.

**`m` is desilike's `dm`, with no m_fid offset** (the mean labels' convention).
The template's own `m_fid` is a different zero-point, −0.67 on LRG2, and adding
it put the first bias diagnostic off by exactly that.

**No label moves.** The reduction's Jacobian now depends on (df, dm), but at the
label convention (1, 0) it collapses to §126d's constants, and `cov_params`
defaults to None. Verified bit-identical on the regression grid and to 1e-13 on
stored v4 rows.

**Cost:** 3.3x a label sample, 43-102 s against 15-51 s. A default run is
unaffected.

## §162 — the closure, the regression harness and the fixed-template analysis all run the label build (2026-09-21)

**The closure scored whichever cell its caller asked for.** Every arm went
through `compare_to_desi.our_forecast`, which makes its own
`build_shapefit_likelihood` call with defaults of Kaiser and unwindowed -- 1.6-2.1x
on σ with two ρ signs inverted (S15/S16), in a cell the labels left at S151. And
`comparison_plots --theory rept+windowed` built S149's covariance-only corner
(D_J 1.572) while reading like the production cell. This is bao/§123's shape.
No number quoted recently was wrong -- the production callers pass the right
arguments -- but that was the callers' discipline, not the code's.

**The regression harness pinned the wrong cell entirely.** `regress_sigmas`
called the builder directly and inherited `windowed_cov=False`, so every
ShapeFit baseline has been the unwindowed Gaussian + SSC since S151. It could
not have caught a change in the windowed covariance, which is most of what a
label is. Same defect in bao's Fourier arm (bao/§128).

**Fix.** One build behind the labels -- `fourier_space.build_prod_likelihood`,
which `run_fisher` itself uses -- and everything that claims to reproduce the
labels goes through it: the closure (`desi_reference._prod_covar_targets`, which
builds `generate_covar_data`'s task and runs the label worker, mirroring bao's
`_prod_fourier_targets`), the regression harness, and both builds inside S161's
`fixed_template_fisher`. The fiducial cosmology, previously copied in four
modules, is `core.FIDUCIAL_SAMPLE`.

**`run_fisher` now defaults to the production cell**, resolving the window per
tracer when none is passed. It defaulted to unwindowed: the labels were right
only because the worker passed both halves explicitly, and every other caller
silently got the cell the labels left at S151 -- `validate_forecast`'s fiducial
σ table, N-scaling and nuisance checks, and `plot_ntracers_dependence`. Those
now report the production cell, so their printed numbers change.

**`validate_forecast --check kmax` is deleted.** It existed to measure how much
information came from the "broken high-k region" where the Kaiser quadrupole
went negative (§4/§5). Run once more under the current REPT model before
removal: P2 stays positive to k = 0.198 on all six tracers, so the region it
diagnosed no longer exists. Its σ-vs-kmax table was the last thing it offered
(truncating to 0.15 costs 11-16% in σ, unwindowed), and nothing in the
pipeline asks that question -- the fit kmax is fixed at DESI's 0.20. It also
could not have been moved to the label cell: windowed kernels exist only at
kmax 0.20.

### Measured

```bash
python comparison_plots.py score --cov-series labels windowed_conv
```

```
label generator (production cell)         0.110   0.1288   D_J 0.828
thecov windowed cov + our window          0.110   0.1288   D_J 0.828
```

Identical, and D_J 0.828 is the production cell's value from S149/S133: nothing
moved. The fixed-template refactor is bit-identical too -- LRG2 at Ω_m 0.246 and
0.545 reproduce the previous targets and fit diagnostics to 0.0.

**Baselines are incomparable across this entry.** Old dump against new: 700
arrays differ at O(1) relative (`C_total` 1.5x, `rho_qiso_qap` by 0.16) -- that
is the cell, not a regression. The new baseline is
`regress_dumps/baseline_S164_c4ad2bd.npz`. Exact equality still holds in the
production cell: two consecutive dumps are bit-identical (1110 arrays).

**CORRECTION to S160.** Its "the nondeterminism lives on the windowed path" is
too broad. The single-process harness reproduces the windowed computation
exactly; the ~1e-10 run-to-run differences S160 saw came from separate worker
processes in a 12-24-wide pool. Read it as the parallel generator path.

### Traps

**The generator's sample carries only the VARIED parameters**; w0/wa ride in the
task's `param_defaults` element and are merged inside `run_fisher`. A test
helper that merges them into the sample agrees with a closure making the same
mistake -- `tests/shapefit/test_closure_matches_labels.py` failed on exactly
this before it passed.

**Mirrored trees mean mirrored test basenames.** Without a package marker pytest
imports test modules by basename, so S161's `test_fixed_fiducial_template.py`
(also in `tests/bao/`) broke `pytest tests/` while `pytest tests/shapefit`
passed. `tests/{bao,shapefit}/__init__.py` fix it.

**The worker body is `fourier_space.covar_task`** -- `run_fisher`'s full dict
for one task -- and the worker is it plus the projection onto the targets, the
shape of bao's `fisher_sigma_task`. The closure calls it, so
`_prod_covar_targets` returns z_eff, f_sigmar_fid and m_fid beside the targets,
and the `labels` series no longer runs a second, unwindowed build just to read
f_sigmar_fid. `windowed_conv`, `conv_only` and the chain series take the
labels' window (`window_matrix.fit_wmatrix`) instead of building the
covariance-only corner to read its k-grid; that grid differed from the fit grid
by float rounding (2.8e-17), which had moved `windowed_conv` by ~1e-14 against
`labels`. The cosmology resolver is `core.resolve_cosmology`, as in bao;
`mcmc.cosmology` delegates to it, and the closure no longer imports the MCMC
module to name a cosmology.

## §163 — the builder refuses mixed window cells (2026-09-21)

S149's corners -- windowed covariance with bare derivatives, and the mirror --
are not worse forecasts but invalid ones: F = Dᵀ C⁻¹ D needs D and C to describe
the same observable. They exist to measure the size of that mistake, and no
corner is a number anyone can quote.

`build_shapefit_likelihood` now refuses a half-set window pair, as bao/core.py
has since bao/§127g, unless the caller passes `allow_mixed_window=True`. Only the
series that build the S149 crossing on purpose do. **`cov_override` is exempt**:
the override is the covariance, so our `windowed_cov` says nothing about what it
describes -- DESI's bundle covariance beside that bundle's rotated window
(§127a) is the right pairing, and nothing here can check an external covariance.

The theory suffix `+windowed` is renamed `+windowedcov`: the old name read like
the production cell. argparse rejects it, so it cannot silently switch cells.

## §164 — regression dumps record what they are (2026-09-21)

A dump recorded its configuration nowhere -- the `.log` beside it is stdout, and
the filename was whatever someone typed. Both baselines on the box before S162
were the unwindowed cell with nothing in either file saying so.

Every dump now carries `util.regression_provenance` under `provenance/*`
(commit, branch, dirty flag, dependency SHAs), and -- the part that matters --
**`build_args`, every argument as the builder actually resolved it**.
`build_prod_likelihood`
binds its call against the real builder signature and applies the defaults
(`util.resolved_call`), so the dump records every argument the builder saw,
including the ones no caller wrote: `klim_spec`, `ells`, the theory class,
`kernel_kmin`, `windowed_cov`, and the window matrix by content hash. Stored per
tracer under `provenance/build_args/<tracer>/<arm>/<arg>`, and required to be
identical across the grid's cosmology rows.

That replaced a first version that recorded a sentence typed into the harness
(then called `cell`). Nothing checked it against the build, so a changed default
would have left it -- and `compare`'s check, comparing two copies of it --
unchanged: the same second copy of the configuration this whole run of entries
removes. The sentence survives as the `description` field, a label only.

"Cell" is reserved for its S149 meaning -- one of the four window combinations,
"production cell" the both-windowed one. The first version stretched it to mean
the whole build configuration, a third sense for a word already used for mesh
cells in the FKP normalisation (S46).

Every arm records `build_args`: the covar arm from the likelihood build, the
mean arm from the extractor (`fourier_space.mean_build_args` -- its
`initialize` defaults plus the cache's z quantisation, from the one
`_MEAN_EXTRACTOR_KWARGS` the extractor is also built from). The recording and
the reporting are shared, `util.record_build_args` and
`util.report_provenance`, rather than copied into each harness.

`compare` reports provenance rather than diffing it, except `build_args`:
**any differing build argument fails the comparison**, listed by name, and a dump
without `build_args` is refused outright. Limit: arguments left
`None` for the builder to resolve from `tracers.yaml` record as `None`, so this
catches changes to CODE, not to that data file; the harness passes `area`
explicitly for that reason.

**`git_dirty` now counts modified TRACKED files only** (`util.git_provenance`,
so this reaches MLflow's run tags too). Counting untracked files stamped every
artefact beside a scratch note as unreproducible, and a flag that always fires
is one nobody reads. `git_untracked` keeps the count, for the case where an
untracked module shadows something.

⚠ **Take baselines from main, not from a PR branch.** This repo updates PRs by
rebase, which rewrites commit IDs, so a dump made on a PR branch records a
`git_commit` that the merge orphans. The first baselines under this entry show
it: they record `c4ad2bd` on `shapefit-closure-labels`, and after #56 was
rebased twice that commit is on no branch, local or remote -- the identical
change is `97ebe68` -- so a fresh clone cannot check out what the baseline
claims to come from. Their labels are still correct; their provenance points at
nothing. Regenerate after merging, where the commit is permanent.

## §165 — FFTW plans are chosen by timing: the run-to-run nondeterminism, found and removed (2026-09-23)

**CORRECTION to S162** (and so to S160 as S162 read it). S162 said the ~1e-10
run-to-run differences come from "separate worker processes in a 12-24-wide
pool", and that the single-process harness is exact. Neither holds. The cause is
**CPU load**, and a wide pool is simply the usual way to create it. The
single-process harness is exact only on an idle machine. The first ShapeFit
baseline from main (`673b3d2`), dumped beside three other dumps, disagreed with
its own repeat on 672 of 1110 arrays (up to 1.5e-8, all covar). Every mean
array matched.

**Cause.** velocileptors, REPT's engine, builds its spherical-Bessel FFTs as
`pyfftw.FFTW(...)` with no `flags`. That means FFTW_MEASURE: FFTW times the
candidate algorithms and keeps the fastest. Under load the timings change, a
different algorithm wins, and it rounds differently.

**Measured.** 12 concurrent builds of the LRG2 fiducial production likelihood,
with 48 busy-loop processes saturating the 64-core box, under four setups:

| arm | JAX/XLA | FFTW planner | distinct results | spread in `cov_phys` |
|---|---|---|---|---|
| as shipped | unpinned | MEASURE | 6 of 12 | 3.7e-11 |
| JAX pinned to 1 thread | pinned | MEASURE | 2 of 12 | 2.2e-11 |
| planner fixed | unpinned | ESTIMATE | 1 | 0 |
| planner fixed | pinned | ESTIMATE | 1 | 0 |

(Spread is the largest deviation relative to the largest element.) Pinning JAX
narrowed the scatter but did not remove it. FFTW_ESTIMATE, which plans without
timing anything, removed it with or without JAX pinning. The production fix
(below) reproduced this: 12 loaded copies identical to each other and to an idle
run, bit for bit, in `obs_flatdata`, `C_gauss` and `cov_phys`. Over the whole
harness too: a full dump with the fix, taken beside 60 busy-loop processes, is
bit-identical to one taken on an idle machine (all 1110 arrays).

**Fix.** `core._deterministic_fftw_plans`, run when `shapefit.core` is imported,
wraps `pyfftw.FFTW`. Any timing planner (MEASURE, PATIENT, EXHAUSTIVE) becomes
ESTIMATE, every other flag is kept, and a call with no flags gets ESTIMATE.
velocileptors is pinned and third-party, so the flag is set here rather than
patched there. A build is also slightly faster (30.3 s vs 31.1 s for LRG2),
because timing the candidates is not free. Tests:
`tests/shapefit/test_deterministic_fftw.py`.

**Labels move, at float-noise level.** Changing the planner changes the
rounding once and for all. Against `baseline_main_673b3d2.npz`, a full dump with
the fix differs on the same 672 arrays, all in the covar arm (all 48 design
points × 14 quantities), and nowhere else. The mean labels, z_eff, f_sigmar_fid,
m_fid and the k-grids are bit-identical.

```
sigma_qiso 7.6e-11  sigma_qap 2.2e-11  sigma_f_sigmar 5.1e-10  sigma_m 6.0e-10   (max rel)
rho_*      <= 7.4e-10 absolute (rho_f_sigmar_m)
cov_phys   1.2e-8 rel   C_gauss / C_total 1.7e-9 rel   obs_flatdata 9.5e-11 rel
```

That is five to six orders of magnitude below the emulator's error. **v4 is not
regenerated.** Its labels carry MEASURE jitter of the same size, which is noise,
not bias. It matters only to an exact-equality compare, and that is what this
entry restores.

**The baseline is regenerated after merge**, from main. The old one fails
`compare` against the new code by exactly the table above. That is the fix, not
a regression.

**Still not portable across machines.** With the planner fixed, JAX/XLA is
deterministic for a given thread configuration but not across configurations.
The pinned and unpinned ESTIMATE runs differ in `C_gauss` (1e-17) and
`cov_phys` (1.6e-12, relative to the largest element) while agreeing exactly in
`obs_flatdata`. XLA's CPU reductions split work by thread count, so a baseline
taken here is not bit-comparable with a dump from a node with a different core
count (NERSC's are 128). Compare dumps from the same machine. Not addressed
here.

**bao is unaffected.** Its production build also creates velocileptors FFTW
plans: `core._sigma_v_sq_1loop_rsd` constructs `VelocityMoments` for the
one-loop BAO damping. But the three numbers it reads (`sigmaloop`,
`sigmaloopdot`, `sigmaloopddot`) come from `QFuncFFT`, which uses numpy's FFT.
The timed plans are built and never used for any value that reaches a label,
which matches bao's baselines having reproduced exactly throughout.

**`compare baseline`.** Neither harness recorded which dump is current. Dumps
are gitignored, and a changelog entry naming the file goes stale the next time
the baseline is regenerated: S162 names `baseline_S164_c4ad2bd.npz`, since
replaced by `baseline_main_673b3d2.npz`, which this entry replaces in turn. Both
harnesses now accept `baseline` for either argument of `compare`. It resolves,
via `util.resolve_regress_dump`, to the `regress_dumps/baseline_*.npz` with the
newest `provenance/created` among dumps taken on main from a clean tree, and
prints which file it picked. A baseline is retired by renaming it out of
`baseline_*`. The loaded-machine outlier above is now
`anomalous-under-load_main_673b3d2.npz`, kept as the record of the failure.

## §166 — which code generated v4 (2026-09-24)

`covar/v4` and `mean/v4` (dr1/base, 20000 per tracer, launched 2026-09-17) were
generated from main `e1c3f17`, #51 as merged. The run used the PR commit
`8ac3336`, whose code differs from `e1c3f17` only in `bao/model_config.yaml`.
The datasets record no provenance of their own; the generation logs are
`logs/shapefit_{covar,mean}_v4.log`.

## §167 — a Fisher matrix that is not positive definite is rejected, not patched; why they occur (2026-09-24)

**SUPERSEDED in part by §171 (2026-10-14):** the guard now tests the data
covariance, shared with bao, and the eigenvalue-ratio cut is gone. Point 4's
reading is corrected there: a broken covariance usually gives an ordinary
label. The new guard rejects ~9-16% of BGS/LRG1/LRG2 samples, not ~1%, in
one region at f sigma8(z) >~ 1.

**Found by the v4 covar architecture search.** 1.3% of LRG2's v4 labels (213 of
16000 train, 50 of 4000 test) have every sigma at 1e4-4e5 and every |rho| at the
0.999999 clip. BGS has 0.18%, LRG1 0.32%, LRG3 0.05%, ELG2 and QSO none. The
split is clean: every other row has sigma <= 2.2, four orders of magnitude
below, with nothing in between. The rows sit at high Omega_m (0.40-0.99) but
are scattered there, 2-3% of the rows at any Omega_m above 0.42, not a
contiguous region. They broke raw-target training outright: they set the
z-score, and the bulk of sigma was left in a 1e-5-wide sliver.

### What the code did with them

`_regularize_fisher_matrix` added a diagonal jitter of |min eigenvalue|
whenever the Fisher had an eigenvalue <= 0, and carried on. Rebuilt, degenerate
rows 89 (Omega_m 0.85) and 282 (0.90) have smallest eigenvalues -6.1e-2 and
-1.2e-2. Healthy rows at the same Omega_m bottom out at exactly +6.4e-3, the
floor the nuisance priors set. The jitter left the negative direction
unconstrained, and the label is what came out. It is not even reproducible: row
282 rebuilds to sigma_qiso 4778 against the stored 10770.

### Why the Fisher goes negative: the chain, measured

**1. Only the data covariance can make it negative.** For a Gaussian likelihood
desilike's `Fisher` does not take a numerical second derivative. It builds
F = J^T P J from the model's Jacobian J and the data precision P (fisher.py,
the `is_gaussian` branch), plus the diagonal prior precision. J^T P J is
positive semi-definite whenever P is, so a negative eigenvalue needs a precision
matrix, and so a covariance, that is not positive definite.

**2. At the degenerate rows the covariance is not positive definite.** Row 89's
72 x 72 covariance (l = 0, 2, 36 k-bins each, k 0.0225-0.1975) has two negative
eigenvalues, the worst -48.6 against a largest of 2.1e6. Inverted, they become
precision eigenvalues of -4.4e-2, larger in magnitude than the largest positive
one (1.2e-2). Along the Fisher's worst direction those two modes contribute
-0.375, every other mode +0.275 and the priors +0.039. Without them the Fisher is
positive definite, at the +6.4e-3 floor. Healthy row 37's covariance is positive
definite (smallest eigenvalue +84.8). thecov's "Covariance matrix is not
positive definite" warning, printed by every dump, is the same thing on its
full grid.

**3. The cosmology breaks it, not the density.** Smallest covariance eigenvalue:

| row | as generated | its cosmology, DR1 N | fiducial cosmology, its N |
|---|---|---|---|
| 89 (Omega_m 0.85) | -48.6 (2 negative) | -36.1 (2 negative) | +161.5 |
| 282 (Omega_m 0.90, ln10As 3.90) | -1.7e4 (4 negative) | -1.7e4 (4 negative) | +222.4 |

The broken modes sit at k ~ 0.13-0.18, the top of the fit range. Every
covariance is positive definite truncated to k <= 0.10. In row 89 each
multipole block is positive definite on its own and only the l=0 x l=2 cross
terms are too large; in row 282 the quadrupole block itself is broken.

**4. The covariance is built from a model that has gone negative.** The windowed
Gaussian covariance takes the REPT multipoles (P0, P2, P4 on the extended k
grid) at the sample's cosmology. At these cosmologies the model's P(k,mu) is
negative along the line of sight (mu = 1) inside the fit range, which no power
spectrum can be:

| row | Omega_m | Fisher | P(k,mu) < 0 from | worst min_mu P / P0 | P2/P0 there |
|---|---|---|---|---|---|
| 89 | 0.85 | not positive definite | k = 0.088 | -20.9 | -15.0 |
| 282 | 0.90 | not positive definite | k = 0.053 | -18.6 | -12.8 |
| 338 | 0.96 | not positive definite | k = 0.093 | -25.8 | -18.6 |
| 37 | 0.86 | fine | k = 0.143 | -7.8 | -6.5 |
| 52 | 0.86 | fine | k = 0.113 | -69.2 | -51.4 |

A negative P(k,mu) does not by itself break the covariance: it is built from
products of multipoles through the window, and stays positive definite unless
the cross terms outgrow the autos. So the degenerate labels are the minority of
invalid-model samples where the breakdown also reached the covariance. The rest
(rows 37, 52) produce a finite, ordinary-looking label from J and C that both
come from an unphysical model.

**5. It is not the nuisance convention.** The labels set only `b1p` (= b1_E x
sigma8(z), 1.28 at row 27); b2p, bsp, every counterterm and every stochastic term
are at their desilike prior centres, which are 0. Zeroing each group in turn at
row 27 (Omega_m 0.59, min P/P0 = -75, P0 itself negative) changes nothing to the
last digit. With linear bias alone the one-loop model goes negative: this is
perturbation theory failing, not a fiducial-value choice.

### How much of the prior, and where

64 random LRG2 train rows rebuilt: 15 (23%) have P(k,mu) < 0 somewhere in
k 0.02-0.2, and 6 of those have P0 itself negative.

| Omega_m | rows | invalid model |
|---|---|---|
| < 0.4 | 23 | 0 |
| 0.4-0.5 | 9 | 1 |
| 0.5-0.6 | 6 | 4 |
| 0.6-0.8 | 16 | 4 |
| 0.8-1.0 | 10 | 6 |

Every invalid row has growth rate f >= 0.9 at LRG2's z_eff, i.e. Omega_m(z) near
1. That is necessary but not sufficient: valid rows reach f = 0.99. No single
quantity separates them. Rows misclassified by the best single cut on:

| quantity | misclassified |
|---|---|
| f sigma8(z) | 5 / 64 |
| f sigma_v | 6 / 64 |
| sigma8(z) | 7 / 64 |
| sigma_v | 8 / 64 |
| f | 10 / 64 |
| Omega_m | 10 / 64 |

Invalid and valid samples are interleaved throughout f >= 0.9 (above
Omega_m 0.8, 6 of 10 invalid and 4 fine); below f = 0.9 none failed. The
failures are all at mu = 1, where the one-loop redshift-space terms scale
roughly as (f k mu sigma_v)^2. With f ~ 1, sigma_v ~ 5 Mpc/h and k = 0.2 that
is ~1, where a one-loop expansion of the line-of-sight damping stops being a
small correction. REPT's IR resummation damps the BAO wiggles only, not this.

**What the guard below catches: about 1 in 15 of the invalid samples.**
Directly, 1 of the 15 invalid rows has a degenerate label (7%, one hit, very
uncertain). Combined, 1.33% degenerate over all rows against 23% (14-36%)
invalid gives ~6% (4-10%). The other ~94% are ordinary-looking labels that no
check on the label can find.

### Decision (2026-09-24): the Fisher guard only, for now

- **No prior cut.** There is no region of the prior that is invalid as a whole.
  Cutting the high-f part drops its valid half; the prior stays as it is.
- **No per-sample validity rejection.** Rejecting on P(k,mu) < 0 would catch
  them all (the multipoles are already computed), but it leaves holes scattered
  through the high-f region rather than a boundary.
- **The invalid-model labels that pass are kept.** In that region the emulator
  reproduces what DESI's configuration (REPT to k = 0.2, DESI's nuisance priors)
  outputs, which is not a valid forecast there.
- **Not pursued:** fitting each sample only to the largest k where its model
  stays positive. That is principled, but the labels would jump between
  neighbouring cosmologies.
- **Not surveyed:** the other five tracers. They have fewer degenerate rows
  (BGS 0.18%, LRG1 0.32%, LRG3 0.05%, ELG2 and QSO none), which says nothing
  directly about their invalid-model fraction.

### Fix

`_positive_definite_fisher` raises `NonPositiveFisher` when the smallest
eigenvalue is not above 1e-12 of the largest; the pinv fallback after the
Cholesky solve goes too. It is relative rather than a bare `> 0` because a zero
eigenvalue comes back from `eigvalsh` as +-1e-17, which the Cholesky solve would
turn into the same enormous sigma. Healthy label matrices sit at condition
numbers of 4e8-2e9, a 500x margin. The covar worker already turns an exception
into a failed sample, and `generate_dataset` draws until it has the requested
number accepted, so rejected samples are replaced, as for the Omega_m cut. They
are counted in the generator's single "failed" tally. Tests:
`tests/shapefit/test_nonpd_fisher.py`.

Every caller of the reduction now refuses such a matrix, not only the
generator: the closure, the MCMC walker ball, `fixed_template_fisher`,
`compare_to_desi`. None of them runs where it fires, and a loud failure is the
right outcome if one ever does.

**Healthy labels are unchanged.** Rebuilt row 37 is accepted, with its stored
label to 9.6e-12, the §165 FFTW shift. The regression harness is bit-identical
to `baseline_main_bb8ec91` (1110 arrays): no row of its grid had hit the jitter,
so the current baseline stands.

**v4 still contains the degenerate rows.** It was generated before this entry.
Its replacement is a separate step.

### bao

bao keeps its own copy of the jitter (`bao/fourier_space.py`,
`_regularize_fisher_matrix`), and there it never fired on the rows checked. Ten
LRG2 rows of fourier/v3 rebuilt with current code (the three largest-sigma rows,
up to Omega_m 0.99, three more above 0.8, four random) all have positive-definite
Fishers, and at Omega_m 0.82-0.99 the data covariance stays positive definite
(smallest eigenvalue +20 to +90). Its sigma > 100 rows are the known low-Omega_m
non-detection tail and genuine forecasts; only 2-7 rows per dataset have every
rho saturated. bao's Fourier model is a damped linear template plus a smooth
broadband, with no loop or counterterm terms; its P(k,mu) was not checked
directly.

**Do not port the 1e-12 cut to bao as is.** bao's healthy Fishers carry a very
weakly constrained nuisance direction (smallest eigenvalue ~1e-8 against a
largest ~1e5, condition numbers 1e11-1e13 on every row, ordinary ones included).
A bao guard would have to reject only eigenvalues <= 0.

## §168 — covar/v4 filtered of its degenerate rows; the original kept as covar/old_v4 (2026-09-24)

**SUPERSEDED in part by §171 (2026-10-14):** v4 still holds rows that §171's
covariance guard rejects, ~9-16% of BGS/LRG1/LRG2 train.

**Supersedes S167's "v4 still contains the degenerate rows."** `covar/v4` now
has the rows S167's guard would have rejected removed: those with any sigma >
100. On every file that is exactly the set with all six |rho| at the clip, and
every kept row has sigma <= 2.2.

| tracer | train | test |
|---|---|---|
| LRG2 | 16000 -> 15787 | 4000 -> 3950 |
| LRG1 | 16000 -> 15949 | 4000 -> 3986 |
| BGS | 16000 -> 15971 | 4000 -> 3996 |
| LRG3 | 16000 -> 15992 | 4000 -> 3998 |
| ELG2, QSO | unchanged | unchanged |

371 of 120000 rows dropped. Every kept row is bit-identical to its original, in
the same order.

- **The original is `covar/old_v4`,** a checksum-verified copy taken before
  filtering. Use it to reproduce anything trained or scored on v4 before this
  date.
- **The filter is on the label signature, not a rebuilt Fisher.** Rebuilt rows
  89 and 282 are rejected by the S167 guard, and the gap between the two
  populations is four orders of magnitude in sigma. So the two tests are taken
  to agree; they were not compared row by row.
- **`mean/v4` is unchanged.** The mean pipeline inverts no Fisher.
- **The invalid-model labels S167 keeps are still in**, as decided there.

## §169 — v4 emulator configs: covar keeps 32/13/4 with symlog targets, mean gets 64/4/4, both at 10k epochs (2026-09-25)

Two architecture searches on v4, one per emulator: `autoresearch/shapefit-covar-v4`
and `autoresearch/shapefit-mean-v4`. Their `experiments.md` holds the full logs.
The user set the goal: a passable config at the production 10k-epoch schedule,
not the best achievable. Longer schedules always helped, and no plateau was
reached; doubling to 20k cut the error ~42% for both emulators.

**covar -> `default`: 32/13/4 (unchanged) with `log_normalize: true`.**
Filtered v4 (S168), LRG2, 10k epochs, 3 seeds. sigma is relative error, rho is
absolute error x100, "band" is Omega_m 0.25-0.45:

| config | arm | phys | sigma band p50 | sigma band p90 | rho band p90 |
|---|---|---|---|---|---|
| 48/13/4 | raw | 3.69e-4 | 0.081% | 0.40% | 0.19 |
| 48/13/4 | symlog | 3.97e-4 | 0.075% | 0.27% | 0.19 |
| 32/13/4 | raw | 5.82e-4 | 0.135% | 0.64% | 0.25 |
| 32/13/4 | symlog | 6.92e-4 | 0.143% | 0.46% | 0.28 |
| 32/8/4, 24/13/4 | raw | ~9.9e-4 | ~0.23% | ~1.06% | ~0.39 |

- **The filter mattered beyond the raw arm.** The same symlog nets were
  2.2-2.6x worse on the unfiltered data: 48/13 1.02e-3, 32/13 1.49e-3. The seed
  spread also fell from 31% to 5%. The 1.3% degenerate rows were costing the bulk
  fit, not only the raw z-score.
- **Capacity ordering unchanged across the filter:** 24/13 ~ 32/8 < 32/13 < 48/13.
- **Why 32/13:** it is the smallest net inside the target (sigma band p50 <
  ~0.3%, p90 < ~1%). 48/13 is ~1.6x better at 2.2x the parameters.
- **Why symlog:** raw wins LRG2's median by ~16% but loses the tail. QSO, whose
  data the filter did not touch, shows the same pattern: sigma p90 1.22% raw
  against 0.33% symlog.
- **Production check:** `train.py` on the filtered v4 gives phys 6.58e-4 on
  LRG2 and 3.68e-4 on QSO, against the sandbox's 6.92e-4 and 3.50e-4
  (MLflow `shapefit_covar_v4_search`).

**mean -> new `mean` block: 64/4/4, no target transform.** mean/v4, LRG2, 10k,
3 seeds, mean-over-targets absolute error p50:

- **The range is small.** From 3.21e-5 for the 32/13/4 default to 2.69e-5 for
  96/6/4. 64/4/4 sits at 3.32e-5, inside the seed spread, with 4 residual
  blocks instead of 13 (~3x faster per epoch). 32/4/4, at 4.84e-5, is the first
  net outside it.
- **The errors are tiny.** About 1e-5 on the q's and 5-7e-5 on f_sigmar and m,
  against ShapeFit sigmas of 0.04-0.08 on LRG2.
- **Production check:** `train.py` gives 3.15e-5 on LRG2 and 2.60e-5 on QSO
  (MLflow `shapefit_mean_v4_search`). A re-labelling of 40 held-out rows with
  the live generator matched.
- **It needs its own block.** A mean run without `--nn-model` falls back to
  `default`, which is now the covar config. `log_normalize` would be a no-op,
  since it only touches `sigma_*` columns.

**Selection caveat for mean.** train.py's `phys` selection metric covers
`sigma_*` targets only. For mean it silently falls back to the test loss and
still logs it as a "phys score". In 1 of 51 search runs that picked a poor
checkpoint (3.4x worse than the run's end). Recorded as a harness gap with the
others in the search branches.


## §170 — survey volume via bao's helper, `BaseFootprint`; the windowed path no longer builds the unwindowed covariance, which moves labels ≤2e-4 (2026-10-13)

Two changes, landed together. The first is bit-identical. The second
deliberately changes the windowed labels, by a small, traced amount.

### 1. Footprint cleanup, as bao/§130 (bit-identical)

- The shell volume comes from `bao_core.comoving_shell_volume`. It used to
  come from a `CutskyFootprint` built only to read `.volume`.
- The per-slice and `fisher_veff` z_eff volumes go through
  `bao_core.comoving_volume_chi3`.
- The footprint desilike's covariance consumes is a `BaseFootprint` with
  that volume passed in. `CutskyFootprint` is no longer used in `shapefit/`.

This analysis samples no Omega_k, so every value is the same float as
before. Verified bit-identical on the windowed harness cells (BGS, LRG2) and
on the unwindowed builder (LRG2, QSO at fid, w0wa and high omega_cdm).

### 2. The unwindowed Gaussian is built only when `windowed_cov` is off

`build_shapefit_likelihood` built desilike's unwindowed
`ObservablesCovarianceMatrix`, and its footprint, on EVERY call. The windowed
branch then overwrote `C_gauss_arr` without reading it. On the label path
that is ~2.1 s of a ~27 s LRG2 sample (~8%). Both now live in the unwindowed
branch, the structure bao's builder already had.

**It was not dead: it moved the labels.** The exact compare caught it; the
test suite (187 passed) did not. The discarded call re-initialises the
observable's theory onto desilike's covariance integration grid. That theory
shares `template` with `_theory_ext`, the theory the windowed covariance is
evaluated on, so the template's k-range moves with it. Captured at the
moment the windowed covariance runs, LRG2 at the fiducial:

```
                          with the discarded call          without it
theory.k                  1515 pts, k 1e-4 .. 0.499        101 pts, k 0.01 .. 0.2
template.k (500 pts)      from k = 5e-5                    from k = 2.5e-4
_theory_ext.k             identical                        identical
template param values     identical                        identical
_theory_ext.power         -- differs by up to 1.2e-4 relative --
```

The template's interpolation nodes shift, and so does the power the windowed
covariance sees. So until now the windowed labels depended, at the 1e-4
level, on a side effect of a computation whose result was thrown away. Any
change to desilike's covariance grid would have moved them silently. Without
the call, the theory and template sit on the grids this pipeline asks for.

### Label shift

`regress_sigmas.py dump` before (main 1bdc980) and after, same machine:
624 of 1110 arrays differ. They are all covar covariance and target arrays
(`C_gauss`, `C_total`, `cov_phys`, sigma_*, rho_*), at every grid point and
for every tracer. The mean pipeline and the data vectors (`obs_flatdata`)
are bit-identical.

```
          sigma after/before - 1, over all 8 grid points     max |delta rho|
BGS       -1.95e-04 .. -2.2e-07                               9.1e-05
LRG1      -1.09e-04 .. -2.1e-07                               7.2e-05
LRG2      -8.64e-05 .. -1.8e-07                               5.4e-05
LRG3      -4.38e-05 .. -1.4e-07                               3.8e-05
ELG2      -2.01e-05 .. -9.9e-08                               2.3e-05
QSO       -4.13e-06 .. -4.4e-08                               5.1e-06
all       median -4.3e-06; every one of the 192 sigmas decreases
fid only  -1.8e-05 .. -3.0e-07
```

**Consequences:**

- **Existing datasets are not regenerated.** That is an order of magnitude
  below emulator error. Training rows generated before and after this entry
  differ at up to 2e-4 in sigma, so do not treat a mixed set as exact.
- **No new baseline yet.** The next `baseline_main_*` dump after merge
  carries the new convention.
- **The unwindowed path is unchanged.** It still builds the covariance first,
  so it was bit-identical in both steps.

## §171 — the Fisher guard tests the data covariance, shared with bao; it rejects more than §167's did, in one high-f sigma8 region (2026-10-14)

**CORRECTION to §167 and §168; SUPERSEDES §167's `_MIN_EIG_RATIO` guard.**
The guard is now one module shared with bao, `desilike_emulator.fisher_guard`
(described in bao/§132). It rejects a sample when the fit-range data
covariance the likelihood holds has an eigenvalue <= 0. That is the cause
§167 traced, at point 1: F = J^T P J + prior precision, so it can go negative
only through P.

What changed in shapefit:

- `_positive_definite_fisher` and `_MIN_EIG_RATIO` are deleted.
- `_cov_keep_from_fisher_matrix` wraps the shared Cholesky solve, which raises
  `NonPositiveFisher` on failure. There is still no `pinv`.
- `_sf_fisher_reduction` goes through `fisher_matrix`, which checks the
  covariance once the Fisher has run.
- `NonPositiveFisher` is re-exported, so `fs.NonPositiveFisher` still works.

### The sweep

The covar label path (windowed, the task tuple from
`generate_covar_data._backend`) was rebuilt from the stored `covar/old_v4`
inputs with current code, recording the eigenvalues of the covariance and of
the Fisher. Three sets were rebuilt, all through the same code:

- **A.** Every degenerate row in old_v4 (sigma > 100, §168's signature):
  371 rows, all tracers, train and test.
- **B.** Per tracer, 30 healthy-looking rows with Omega_m > 0.4 and 10 uniform
  ones (240 rows).
- **C.** 100 uniform rows from the train split for each of BGS, LRG1 and LRG2
  (300 rows). This gives an unbiased rate over the prior, after the
  Omega_m cut.

### 1. The degenerate v4 rows are all caught

All 371 are rejected by the covariance test (LRG2 263, LRG1 65, BGS 33,
LRG3 10). Each has 1-7 covariance eigenvalues <= 0. §167's rows rebuild as
follows:

| row | smallest cov eigenvalue | negative eigenvalues |
|---|---|---|
| 89 | -48.75 (§167: -48.6) | 2 |
| 282 | -1.7e4 | 4 |
| 338 | -5.4 | 1 |

**10 of the 371 now have a positive-definite Fisher**, sitting exactly at the
6.4e-3 prior floor:

- BGS 141, 3289, 9249, 13649;
- LRG1 4030, 7230, 14936, 15368, and test 145;
- LRG2 6966.

§167's ratio guard would accept these today and emit a label built from a
covariance that is not positive definite. They were degenerate under the
v4-era code. The §170 shift is enough to move a Fisher that sits this close to
the floor.

### 2. The covariance breaks far more often than the label does

**CORRECTION to §167 point 4**, where "the degenerate labels are the minority
of invalid-model samples where the breakdown also reached the covariance".
That reads as covariance broken => degenerate label. The converse fails.

In set B, 22 of 240 rows have a covariance with 1-7 negative eigenvalues but
an ordinary label. The stored sigma is 0.05-0.23 and the largest |rho| is
0.85-0.96. All 22 are at Omega_m > 0.5: BGS 7, LRG1 8, LRG2 7, and none in
LRG3, ELG2 or QSO. Their Fishers are positive definite because the negative
precision modes project only weakly onto the parameters. No check on the
label, or on the Fisher, can find them.

Set C, unbiased over the prior (binomial error ~3%):

| tracer | rejected by the covariance test | by §167's ratio test, same code | v4-degenerate |
|---|---|---|---|
| BGS | 13 / 100 | 0 / 100 | 0 |
| LRG1 | 14 / 100 | 1 / 100 | 0 |
| LRG2 | 8 / 100 | 4 / 100 | 3 |

Every rejection in any set is at Omega_m >= 0.40. That is the high-growth
region §167 traced to REPT's P(k,mu) going negative.

### 3. Why the ratio check is dropped

Over all 911 rebuilt rows, the ratio check never fires where the covariance
check passes (0 rows). On the 483 accepted rows:

- the Fisher's smallest eigenvalue is the 6.4e-3 prior floor;
- min/max is 3.4e-10 to 4.6e-7, a factor of 340 or more above the old 1e-12
  cut;
- the smallest covariance eigenvalue is 0.59.

§167 kept a relative cut because an exactly-zero Fisher eigenvalue comes back
as +-1e-17. When P is positive definite, F = J^T P J + prior precision is at
least the prior precision. A zero eigenvalue would need a direction with
neither a Gaussian prior nor any data constraint, which is a model-structure
fault that would show up on every sample, not a sporadic one. On 483 rows the
smallest eigenvalue was the prior floor every time. The ratio was also the
piece that bao could not share (bao/§131, bao/§132).

### 4. Where the rejected samples are: a region, not scattered points

To see whether the rejections cluster, the covariance alone was built for
uniform old_v4 train rows at Omega_m > 0.38: 1200 each for BGS, LRG1 and LRG2,
and 200 each for LRG3, ELG2 and QSO (4200 rows, no Fisher). The build is
`build_prod_likelihood`, with the task from `generate_covar_data`. The
sweep reproduces §167's rows: row 89 has smallest eigenvalue -48.75 and
P(k,mu) < 0 from k = 0.087; row 37 has +84.8 and P(k,mu) < 0 from k = 0.139.

| tracer | rejected at Om > 0.38 | over the prior | f sigma8(z) where half are rejected | error of the best single cut | rejections with P(k,mu) >= 0 |
|---|---|---|---|---|---|
| BGS | 266 / 1200 | 14.7% | 1.24 | 5.3% (on f sigma8(z)) | 0 |
| LRG1 | 287 / 1200 | 15.9% | 1.14 | 4.6% | 0 |
| LRG2 | 165 / 1200 | 9.2% | 1.19 | 3.6% | 0 |
| LRG3 | 2 / 200 | 0.7% | -- | -- | 0 |
| ELG2, QSO | 0 / 200 each | 0 | -- | -- | -- |

"Over the prior" is the rejection rate times the 66% of v4 rows at
Omega_m > 0.38.

- **A region with a soft edge.** Taking BGS, LRG1 and LRG2 together, f sigma8(z) < 0.75 was rejected
  0 of 1714 times, 0.75-1.0 was rejected 1 of 775, and >= 1.5 was rejected
  256 of 256. The edge has width: half of the rows are rejected at 1.14-1.24,
  and the 10-90% range spans about 1.0-1.4. Fitting log f and log sigma8(z)
  separately puts about twice the weight on f, so the cut is closer to
  f^2 sigma8 than to f sigma8.
- **Neighbours agree.** In the normalised 6-d input space, 75-83% of the 10
  nearest neighbours of a rejected row are also rejected. Around an accepted
  row it is 4-6%, against a base rate of 14-24%. A label permutation gives
  p = 0.002, which is the smallest p the 500 permutations can resolve.
- **The edge is predictable.** Logistic regression on the six inputs separates
  the two sets with cross-validated AUC 0.994-0.998. On cosmology alone it is
  0.990-0.994, and on N_tracers alone 0.56-0.60. The covariance breaks
  because of the cosmology, not the density, as §167 point 3 found.
- **The rejections sit inside the P(k,mu) < 0 set.** Every one of the 720
  rejected rows has P(k,mu) < 0 somewhere in k 0.02-0.2. The test rejects
  38-52% of the P(k,mu) < 0 rows in BGS, LRG1 and LRG2.
- **Where this sits physically.** The edge is at f sigma8(z) ~ 1.0-1.4. DESI's
  measured f sigma8 is ~0.4-0.5 at these redshifts. The region is reached
  only at large A_s together with high Omega_m. Rows with ln10A_s < 2.2 were
  rejected 1 time in 962; rows with ln10A_s >= 3.4 were rejected 42-61% of
  the time.

This also qualifies §167's "no single quantity separates" for the P(k,mu) < 0
set. There, f sigma8(z) misclassified 5 of 64 rows (8%). Here the best f sigma8(z)
cut misclassifies 3.6-5.3% of rows. Neither is a sharp cut, but both describe a region.

### Consequences

- **Generation rejects more.** A new covar dataset redraws roughly 9-16% of
  BGS/LRG1/LRG2 samples, all at Omega_m >= 0.4, where §167's guard redrew
  0-4%. The rejected samples form one contiguous region at high f sigma8(z)
  (section 4), not scattered holes. The emulator gets no labels there and
  extrapolates into it.
- **Negative P(k,mu) on its own is still accepted.** The covariance test
  rejects only 38-52% of the rows with P(k,mu) < 0 (section 4). The rest keep
  their labels, as §167 decided.
- **§168's filtered v4 still contains rows this guard would reject.** §168
  removed the sigma > 100 rows and took them to agree with a rebuilt-Fisher
  test. They do agree with that test, but the covariance test also rejects the
  set-B kind of row. That is ~9-16% of the BGS/LRG1/LRG2 train rows
  (section 4). v4 is not regenerated or re-filtered here.
- **Healthy labels are bit-identical.** `regress_sigmas.py dump` was run on
  clean main `e44252d` and again with this change, on the same machine:
  `OK: all 1110 arrays bit-identical`. The current baseline, `673b3d2`,
  predates §170 and no longer matches main, so the compare was before vs
  after. The before dump says `git_dirty: true` only because provenance is
  written when the dump finishes, after the edit landed.

Tests:

- `tests/shapefit/test_nonpd_fisher.py`, fast: the refusal, the covariance
  check inside `_sf_fisher_reduction`, and the worker's failed sample.
- The same file, slow: v4 LRG2 row 89 is refused by the covariance check, and
  row 37 still reproduces its stored label to 1e-3.
- `tests/test_fisher_guard.py` covers the shared module.

## §172 — label generation is resumable (2026-11-12)

`shapefit/generate_covar_data.py` runs bao's `core.generate_dataset`, so it
gets bao/§145 unchanged: finished rows go to `{save_path}/{tracer}_partial.npz`
as the run goes, `--resume` continues a killed run under the same arguments,
and pooled runs now return rows in draw order rather than completion order.
Labels are unchanged; see bao/§145 for what is recorded and checked.
