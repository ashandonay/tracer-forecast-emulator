# AGENTS.md

Orientation for agents working in `tracer-forecast-emulator`. This file does **not**
document the pipelines — the per-directory READMEs do, and they are
authoritative. This file says where to look, how to run things, what the repo's
standing rules are, and which traps have already cost real time.

## What this repo is

Two DESI forecast pipelines (`bao/`, `shapefit/`) that compute Fisher/MCMC
errors as a function of `(cosmology, N_tracers)`, plus the PyTorch emulator
stack (`train.py`, `eval.py`, `util.py`) that learns those errors for
bedcosmo's `num_tracers` experiment. `plotting/` is the shared figure layer,
`autoresearch/` the architecture-search sandbox, `tests/` the regression suite.

The package lives in `src/tracer_forecast_emulator/`. Below, `bao/`,
`shapefit/`, `plotting/`, `data/` and the modules `train.py`, `eval.py`,
`util.py` mean paths under it; `tests/`, `survey/`, `scripts/` and
`autoresearch/` are at the repo root.

Public repo. Omit session links from commits and PRs (`Co-Authored-By` is fine).

## Where authority lives

| Question | Read |
|---|---|
| How to run a pipeline, its CLIs, its conventions | `bao/README.md`, `shapefit/README.md` |
| Emulator training / eval / data layout / `scale_data.py` | root `README.md` |
| Shared figures, marker + colour scheme | `plotting/README.md` |
| Architecture search and promotion protocol | `autoresearch/README.md`, `autoresearch/program.md` |
| **Why** a choice was made, and whether it still stands | `bao/CHANGELOG.md`, `shapefit/CHANGELOG.md` (frozen at bao §166, shapefit §172) |
| What each version changed for users | root `CHANGELOG.md` |
| Vendored DESI tables and their origin | `data/dr1/PROVENANCE.md`; builders in `survey/README.md` |

### The changelogs are the real memory

Both start with a `READ THIS FIRST` header — read it before citing any section.
The short version:

- They are dated lab notebooks (~6.6k and ~15k lines). **Entries are not revised
  when a later one overturns them.** Each file carries a machine-derived index
  of entries a later entry corrects; supersession is marked in-place only where
  someone remembered.
- `S<N>` and `§<N>` are interchangeable and **file-local**. bao §104 and
  shapefit §104 are unrelated entries. Always qualify across files:
  `bao/§104`, `shapefit/§104`.
- Before acting on a section, grep forward for its number.

**Both notebooks are frozen** at bao §166 and shapefit §172. Do not add
entries to them. Record what a change does in the root `CHANGELOG.md` (below),
and the reasoning behind it in the PR description.

## Versioning and the root changelog

Every PR bumps `version` in `pyproject.toml` and adds an entry at the top of
the root `CHANGELOG.md`, following [Semantic Versioning](https://semver.org).
The file's header gives the entry format.

While the version is below 1.0.0:

- **MINOR** (0.x.0): an incompatible change, or a change that moves training
  labels. Incompatible means a change to the public API (`forecast`,
  `predict`, `emulator_box`, the root exports), to the checkpoint format
  consumers read, or to the CLIs' required arguments.
- **PATCH** (0.x.y): everything else, including new features that keep
  existing calls and labels working, behavior and default changes, fixes,
  docs, tests and refactors.

From 1.0.0 on, standard semver applies: incompatible changes bump MAJOR,
backward-compatible features and label changes bump MINOR, and fixes bump
PATCH.

Every entry ends with a **Labels** line. It is `unchanged`, or it names the
analyses and quantities whose forecasts moved and whether datasets and
emulators need regenerating. The regression harness (Standing rules) is how
you know which it is. Bump the version once per PR, not per commit. If main
moves past your version before merge, rebase and take the next number.

## Environment

Pinned: desilike @ `4cfd6bec`, cosmoprimo @ `1b100803`, `lsstypes`. Install
**from the SHAs, never bare `main`** — neither is on PyPI and both report
`Version: 1.0.0` forever, so `pip show` cannot tell two installs apart; read
`direct_url.json` in the `.dist-info`. Commands in `bao/README.md` and
`bao/CHANGELOG.md` §35. `mcmc.py` also needs `blackjax`; shapefit needs
`velocileptors`. NERSC's `~/.conda/envs/emulator` is on older versions — match
the pins before generating training data there.

Run pipeline CLIs from their own directory, with the env's libstdc++ ahead:

```bash
cd ~/tracer-forecast-emulator/src/tracer_forecast_emulator/bao   # or shapefit/
LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \
    ~/miniconda3/envs/emulator/bin/python <script>.py [args]
```

`LD_LIBRARY_PATH` is not optional and not predictable from the command line:
`scipy.optimize` pulls `_highspy` (`GLIBCXX_3.4.29 not found`) and torch fails
the same way at 3.4.30. Set it always.

`SCRATCH` must be set, or output lands under `~/scratch` by the fallback in
`util._scratch_root`.

### Imports: package-qualified

`bao/` and `shapefit/` define ten same-named modules (`core`, `mcmc`,
`fourier_space`, `desi_reference`, `comparison_plots`,
`generate_covar_data`, `dump_fiducial_cov`, `frozen_kernel_check`,
`plot_frozen_kernel`, `regress_sigmas`). Bare `import core` keyed `sys.modules`
on the name, so whichever analysis imported first won and the other silently got
the wrong module — a class of bug whose symptoms never name the cause.

**Every repo-local import is package-qualified**, the repo-root modules
included: `from tracer_forecast_emulator.util import …`,
`from tracer_forecast_emulator.bao import core`. Nothing puts a source directory
on `sys.path` and nothing loads a module by file path, so the install
(`pip install -e .`, src layout, see `pyproject.toml`) is what makes the
package importable, from any cwd. The shell drivers put their own checkout's
`src/` first on `PYTHONPATH`, so a run launched from a worktree uses that
worktree's code; do the same (`PYTHONPATH=<checkout>/src`) when running
Python by hand in a checkout the editable install does not point at.
`plotting/` may import from neither tree — analysis-specific objects are passed
in by the caller.

## Tests

```bash
python -m pytest tests/
```

One process runs both suites. `-m "not slow"` deselects the tests that build
real forecasts: among them the windowed eval path against stored labels and
the closure-equals-labels check (both frames, Fourier in both coordinate
systems, six tracers). Deselect them while iterating, not when deciding whether
a change is safe.

> `tests/README.md` covers the markers, the collision history and why the
> suites now share a process.

`--ignore` (path-anchored), not `norecursedirs` (basename-matched), keeps the
source trees out of collection; the old `norecursedirs` entry also pruned
`tests/bao` and `tests/shapefit`, so a bare `pytest` collected zero tests
silently. Do not reintroduce it.

## Standing rules

- **No fudge factors.** Nothing tuned to reproduce DESI's answer — no
  `covariance_scale`, no `α_stoch`, no free η. Survey *design* inputs (randoms-
  derived window kernels, measured n(z), the DESI systematic table) are inputs;
  DESI's *results* are not. Physics correctness beats reference-matching.
- **Never hardcode `N_tracers`.** The box comes from `util.ntracers_range`:
  the range of N each bin takes over the release's design budget
  (`design_budget.yaml`), in absolute tracer counts. Talk about it as counts or
  budget fractions, not multiples of nominal — those differ by class.
  `tracers.yaml` is analysis-scoped (shapefit uses LRG3, BAO uses LRG3+ELG1) —
  that is deliberate.
- **Run the regression harness across any dependency change.**
  `{bao,shapefit}/regress_sigmas.py dump` before and after, then `compare`. These
  outputs are emulator training labels; the compare is exact-equality. Verify a
  new baseline is reproducible by dumping twice. `compare baseline <dump>`
  picks the current baseline for you (newest `baseline_*.npz` in
  `util.regress_dumps_dir(analysis)`, under `$SCRATCH`, taken on clean main),
  so every checkout and worktree on a machine shares one set. Compare dumps
  from the same machine: XLA's reductions depend on the thread count
  (shapefit/§165).
- **Run output does not live in the working tree.** Figures →
  `util.plots_dir()` (gitignored; names must carry their analysis as a prefix
  where the concept is shared). Logs → `util.logs_dir(analysis)`. Chains →
  `util.chains_dir(analysis)`. Regression dumps →
  `util.regress_dumps_dir(analysis)`. MLflow is per-analysis, so run IDs
  resolve in only one store.
- **Never pin a measured number into a README.** No README quotes per-tracer
  σ/σ_DESI values: shapefit's frozen 6×4 scorecard was deleted rather than
  re-measured (it predated §133 and the §149/§151 windowed cell) and bao never
  had one, because bao's numbers live in `comparison_plots.py`'s own printed
  table and are recomputed every run. Quote the command, not the output —
  `sigma --relative` for the per-tracer figure, `score` for the aggregate.
- **Check a cited section before repeating what a comment says about it.** The
  `--windowed` help text described config-space Grieb's 0.72–0.85 as the
  unwindowed Fourier arm's; bao/§106 pairs that number with the config frame.
  The claim had been copied into a commit message and two files before anyone
  opened §106.
- **Write down what a later entry overturns.** When a change refutes an earlier
  changelog section, say so in the change's root `CHANGELOG.md` entry and PR
  description, naming the section (`CORRECTION`/`SUPERSEDES` bao/§N).

## Traps with a track record

- **`with_now` must be explicit.** desilike's `'peakaverage'` default is not
  DESI's fiducial (`wallish2018`); it crashes chaotically and mislabels σ ~2×.
  Every dataset generated before the 2026-07-16 fix needs regenerating. `v{N}`
  is per-cosmo-model, not a global generation — judge a dataset by date, not by
  version number.
- **Score against the quantity the labels were generated with.** `eval.py`
  resolves it from the checkpoint (`train.py` records it) — let it. Bao's two
  frames, `config` (ξ(s), Grieb) and `fourier` (P(k), windowed thecov), carry
  the same σ-triplet contract but not the same numbers (tens of percent apart
  at DR1, bao/§123), and nothing raises on a mismatch — it just reports a fake
  error (~12% once, ~18–22% again in #16).
- **The closure test runs the label generators; keep it that way.**
  `desi_reference._prod_<quantity>_targets` — `_prod_{fourier,config}_targets`
  in bao, `_prod_covar_targets` in shapefit — build `generate_covar_data`'s
  task and call the worker body. Do not give them their own builder call —
  that is how the BAO closure pinned z_eff and scored unwindowed Fourier for
  months (bao/§123), and how ShapeFit's defaulted to Kaiser-unwindowed
  (shapefit/§162). The same holds for anything else that claims to reproduce
  the labels: it builds through `fourier_space.build_prod_likelihood`. The
  DESI-covariance series beside the closure are diagnostics.
  Generation windows by default now; `--no-windowed` writes to
  `fourier_thetacoords/`, where eval will read it as windowed.
- **`covar` is not a third frame.** As a bao path segment it is the legacy
  `fourier_space.py main()`'s older 2×2 covariance contract
  (`cov_DH_over_rd_DH_over_rd`, …); as an eval quantity in `util.get_pipeline`
  it is the σ-triplet from an unwindowed Fourier `run_fisher`. Same name, two
  meanings, and no `covar/` on disk. For ShapeFit, `covar` is unambiguous.
- **Keep `--maxtasksperchild`.** The covar workers leak; a wide pool has
  OOM-killed the box. Default is 50; do not disable it.
- **Do not read σ off a saved PNG.** Recompute. Saved figures lag committed
  pipeline changes, and some checked-in plots are known stale.
- **Wide priors reach unphysical cosmologies.** ~4% of the BAO Ω_m prior implies
  `ω_cdm < 0`; ~58% of the shapefit raw omega box falls outside
  Ω_m ∈ [0.01, 0.99] and is rejected before CLASS init. Failures there are the
  prior's, not the pipeline's — say which.
