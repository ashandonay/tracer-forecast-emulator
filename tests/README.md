# Tests

```bash
python -m pytest tests/          # 26 tests, ~4 min
python -m pytest tests/bao       # or one suite
```

One process is fine. Both suites together used to fail — 4 failures and 6
errors — and this file used to tell you to run them separately. That was
containment for a defect since fixed; see below.

`SCRATCH` need not be set. The paths fall back to `~/scratch` through
`util._scratch_root()`, which is where the data lives on the dev box.

## Markers

`slow` marks the one test that builds a real forecast rather than checking call
wiring: `tests/bao/test_fourier_eval_windowed.py::test_fourier_reproduces_the_stored_windowed_labels`,
which recomputes rows from the windowed `fourier/v2` training split and asserts
the `fourier` eval quantity reproduces the stored labels. It costs ~40 s and
needs that dataset. `-m "not slow"` deselects it — but it is the only test
covering the windowed eval path against real labels, so deselect it while
iterating, not when deciding whether a change is safe.

Tests that need data absent from the box skip with a reason naming what is
missing. A skip is not a pass: check the reason is one you expect.

## The module-name collision (fixed in #17, do not reintroduce)

`bao/` and `shapefit/` define eleven same-named modules — `core`, `mcmc`,
`fourier_space`, `desi_reference`, `comparison_plots`, `model`,
`generate_covar_data`, `dump_fiducial_cov`, `frozen_kernel_check`,
`plot_frozen_kernel`, `regress_sigmas`. Imported by bare name, `sys.modules`
keys them on the name alone, so whichever analysis imported first won and the
other silently got the wrong module.

It is structurally impossible now: 173 statements across 52 files import as
`desilike_emulator.<tree>.<module>`, which are distinct `sys.modules` keys.
**Write new imports that way.** A bare `import core` in either tree brings the
hazard back, and it will not announce itself — the failures never named the
cause:

- `ImportError: cannot import name '_recon_sigmas' from 'desi_reference'` —
  `bao/mcmc.py` getting *shapefit's* module, which has no such name
- `GLIBCXX_3.4.29 not found` — a script that put `bao/` on the path and pulled
  in `bao/mcmc.py`
- three `test_mcmc_covariance_wiring` failures, from an unrelated test file's
  `sys.path.insert`

Importing by path is not sufficient on its own, which is why the old workaround
did not hold: it guards the outer import, but the loaded module's own bare
imports still resolve through `sys.path`.

## `pytest` used to collect zero tests

`norecursedirs` matches on directory **basename**, so listing `bao`/`shapefit`
to keep the source trees out of collection also pruned `tests/bao` and
`tests/shapefit`. A bare `pytest` collected nothing, silently, and every test
only ran when its directory was named explicitly. `pyproject.toml` now uses
path-anchored `--ignore` instead. Do not reintroduce the `norecursedirs` entry.
