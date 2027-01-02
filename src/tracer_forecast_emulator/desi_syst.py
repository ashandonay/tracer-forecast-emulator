"""DESI DR1's systematic errors, added to a forecast's statistical covariance.

The forecasts and emulators give statistical errors only:

    total covariance = statistical covariance + systematic covariance

Both analyses follow DESI's own treatment.

BAO: DESI adds one budget to the measured distances, the same for every tracer
(DESI 2024 III, arXiv:2404.03000): 0.245% in qiso and 0.3% in qap, uncorrelated.

ShapeFit: DESI adds its systematics to the power spectrum covariance (DESI 2024 V,
arXiv:2411.12021, Sec. 5) and publishes that matrix, so what reaches the parameters depends
on the fit. `survey/make_desi_syst.py` adds DESI's matrix to the forecast's own power
spectrum covariance over a grid of tracer counts, at DESI's fiducial cosmology, and stores
the increase of the parameter covariance. This module interpolates that table in N_tracers.

More tracers reduce the statistical part much faster than the systematic one, so the
systematic share of the error grows with N_tracers.

Limits: DESI's power spectrum matrix stays at its DR1 value whatever the count. The ShapeFit
table holds at the fiducial cosmology only: 15% in omega_cdm moves the QSO qiso part by
about 30%. Lya_QSO has no entry.

Needs numpy only, so bedcosmo can import it without desilike.
"""
from __future__ import annotations

import csv
import functools
import os
from pathlib import Path

import numpy as np

# DESI 2024 III: fractional systematic errors of qiso and qap, uncorrelated.
BAO_SIGMA_QISO = 0.00245
BAO_SIGMA_QAP = 0.003
_BAO_BINS = ("BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO")
_BAO_ISOTROPIC = ("BGS", "QSO")      # DESI fits qiso alone

SHAPEFIT_QUANTITIES = ("qiso", "qap", "f_sigmar", "m")
SHAPEFIT_PAIRS = [(i, j) for i in range(4) for j in range(i, 4)]
_TABLE = "dr1/desi_syst_shapefit.csv"


def _table_path():
    return Path(os.environ.get("DESI_REF_DATA_DIR", Path(__file__).resolve().parent / "data")) / _TABLE


@functools.lru_cache(maxsize=None)
def shapefit_table():
    """{tracer: (N_tracers grid, covariances (n, 4, 4))} in (ln qiso, ln qap, ln f_sigmar, m)."""
    rows = {}
    with open(_table_path(), newline="") as f:
        for row in csv.DictReader(f):
            cov = np.zeros((4, 4))
            for i, j in SHAPEFIT_PAIRS:
                cov[i, j] = cov[j, i] = float(row[f"{SHAPEFIT_QUANTITIES[i]}*{SHAPEFIT_QUANTITIES[j]}"])
            rows.setdefault(row["tracer"], []).append((float(row["N_tracers"]), cov))
    return {t: (np.array([n for n, _ in r]), np.array([c for _, c in r])) for t, r in rows.items()}


def desi_syst_cov(analysis, tracer, N_tracers=None):
    """Fractional systematic covariance of one tracer bin, or None where DESI gives none.

    bao: 2x2 in (ln D_H/r_d, ln D_M/r_d), or 1x1 in ln D_V/r_d for the isotropic bins;
    it does not depend on ``N_tracers``. shapefit: (..., 4, 4) in (ln qiso, ln qap,
    ln f_sigmar, m) at ``N_tracers`` (...), which is required. Entries are linear in
    ln N_tracers between grid points, which keeps the matrix a covariance, and constant
    past the ends of the grid (`util.ntracers_range`).
    """
    if analysis == "bao":
        if tracer not in _BAO_BINS:
            return None
        iso, ap = BAO_SIGMA_QISO ** 2, BAO_SIGMA_QAP ** 2
        if tracer in _BAO_ISOTROPIC:
            return np.array([[iso]])
        # D_H ~ qiso qap^(2/3) and D_M ~ qiso qap^(-1/3).
        return np.array([[iso + 4 / 9 * ap, iso - 2 / 9 * ap],
                         [iso - 2 / 9 * ap, iso + 1 / 9 * ap]])
    if analysis != "shapefit":
        raise ValueError(f"analysis must be 'bao' or 'shapefit'; got {analysis!r}.")
    if tracer not in shapefit_table():
        return None
    if N_tracers is None:
        raise ValueError("ShapeFit's systematic covariance depends on N_tracers; pass it.")
    grid, covs = shapefit_table()[tracer]
    n = np.asarray(N_tracers, dtype=float)
    if not np.all(n > 0):
        raise ValueError("N_tracers must be positive.")
    u = np.interp(np.log(n), np.log(grid), np.arange(len(grid)))
    i = np.minimum(u.astype(int), len(grid) - 2)
    w = (u - i)[..., None, None]
    return (1 - w) * covs[i] + w * covs[i + 1]


def add_desi_syst(cov, analysis, tracer, values, N_tracers=None):
    """Statistical covariance (..., n, n) -> total, in the units of ``values``.

    ``values`` (..., n) turn the fractional covariance into absolute errors. bao: the
    distances (D_H/r_d, D_M/r_d), or (D_V/r_d,) for an isotropic bin. shapefit: (qiso, qap,
    f_sigmar, 1), with ``N_tracers`` (...). A bin without an entry is returned unchanged.
    """
    cov = np.asarray(cov, dtype=float)
    syst = desi_syst_cov(analysis, tracer, N_tracers)
    if syst is None:
        return cov
    values = np.asarray(values, dtype=float)
    if cov.shape[-2:] != syst.shape[-2:] or values.shape[-1] != syst.shape[-1]:
        raise ValueError(f"{analysis} {tracer} needs {syst.shape[-1]} quantities; got a covariance "
                         f"of shape {cov.shape} and values of shape {values.shape}.")
    return cov + syst * values[..., :, None] * values[..., None, :]
