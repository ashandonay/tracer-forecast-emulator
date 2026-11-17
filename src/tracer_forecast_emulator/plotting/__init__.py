"""Shared plotting for the BAO and shapefit analyses.

Lives at the repo root because the top-level directory IS the importable
package `tracer_forecast_emulator` (see pyproject's flat layout), so this is
`tracer_forecast_emulator.plotting`.

Code here must NOT import from `bao/` or `shapefit/`, so it stays
analysis-agnostic. Anything analysis-specific is passed IN by the caller --
see `frozen_kernel.Analysis`.
"""
