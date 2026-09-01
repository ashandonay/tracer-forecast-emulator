# Tests

**Run the two suites in separate processes:**

```bash
python -m pytest tests/shapefit
python -m pytest tests/bao
```

`python -m pytest tests/` runs them in one process and **fails** — 4 failures and
6 errors as of 2026-09-01. Those are an import artifact, not a functional
regression.

## Why

`bao/` and `shapefit/` define nine modules with the same names:

    comparison_plots  core  desi_reference  fourier_space
    generate_covar_data  mcmc  model  regress_sigmas  __init__

So `import mcmc` resolves to whichever directory is earlier on `sys.path`,
silently. `shapefit/core.py:_load_bao_module` exists for this reason and says
so: *"bao/ is deliberately kept off sys.path, because both analyses have a
`fourier_space` and whichever directory came first would win."*

The tests here import across the boundary **by path** rather than by name, but
that is not sufficient on its own: `bao/desi_reference.py:25-26` inserts `bao/`
into `sys.path` at MODULE level, so importing any bao module that reaches it
poisons the path for everything loaded afterwards in the same process. One
process therefore cannot safely hold both packages, whatever the tests do.

## The symptoms never name the collision

Four distinct-looking failures on 2026-09-01, all this one cause:

- `ImportError: cannot import name '_recon_sigmas' from 'desi_reference'`
  — `bao/mcmc.py:56` getting *shapefit's* module, which has no such name
- `ImportError: /lib/x86_64-linux-gnu/libstdc++.so.6: version GLIBCXX_3.4.29
  not found` — a script that put `bao/` on the path and pulled in `bao/mcmc.py`
- three `test_mcmc_covariance_wiring` failures, from an unrelated test file's
  `sys.path.insert`
- `test_nuisance_fid` errors, same mechanism

None of them mentions a name clash, which is what makes this worth writing down.

## The real fix

Splitting the run is containment, not repair. The hazard stays live for any
script, notebook or harness that imports from both packages. Repairing it means
`bao/desi_reference.py` (and the handful of other `bao/` modules listed by
`grep -n "sys.path.insert" bao/*.py`) not mutating `sys.path` at import time.
