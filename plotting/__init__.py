"""Shared plotting for the BAO and shapefit analyses.

Lives at the repo root because the top-level directory IS the importable
package `tracer_forecast_emulator` (see pyproject's flat layout), so this is
`tracer_forecast_emulator.plotting`.

Code here must NOT import from `bao/` or `shapefit/`: both define `core`,
`fourier_space`, `comparison_plots` and friends, and whichever directory came
first on `sys.path` would win. Anything analysis-specific is passed IN by the
caller -- see `frozen_kernel.Analysis`.
"""
