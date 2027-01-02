"""DESI DR1's systematic errors, added to a forecast's statistical covariance.

The forecasts and emulators give statistical errors only. DESI adds systematic errors in
quadrature: for BAO to the distances, for ShapeFit to the power spectrum it fits. This
module holds that part as one fixed covariance per tracer, in the same form for both:

    total covariance = statistical covariance + systematic covariance

More tracers reduce the first term and not the second, so the systematic share of the
error grows with N_tracers. Scaling sigma by a constant ratio instead would let the
systematic part average down with the noise.

Assumed: the systematic covariance does not depend on N_tracers or cosmology. For ShapeFit,
where DESI fixes it in the power spectrum and the parameters see it through the fit, this
holds to about 10% in the systematic sigma for QSO (half to 2.8 times DR1's count) and LRG2
(half to 1.4 times), and to 10-30% for ELG2 (half to DR1's count). It reflects DESI's DR1 modeling; better
modeling would shrink it.

Needs numpy only, so bedcosmo can import it without desilike. Rebuild or check the table with
`survey/make_desi_syst.py`.
"""
from __future__ import annotations

import numpy as np

# Units of 1e-6, fractional (each error over its quantity's value) except for ShapeFit's m,
# which is absolute.
#   bao       (D_H/r_d, D_M/r_d); one entry where DESI fits an isotropic scale (BGS, QSO)
#   shapefit  (qiso, qap, f_sigmar, m)
# Lya_QSO has no entry: its statistical error is not DESI's stat-only fit.
DESI_SYST_COV = {
    "bao": {
        "BGS": [[6.003]],
        "LRG1": [[62.110, -2.675],
                 [-2.675, 1.401]],
        "LRG2": [[10.003, 4.003],
                 [4.003, 7.002]],
        "LRG3_ELG1": [[41.653, -1.735],
                      [-1.735, 9.844]],
        "ELG2": [[2.734, -14.896],
                 [-14.896, 81.143]],
        "QSO": [[6.003]],
    },
    "shapefit": {
        "BGS": [[87.980, 33.568, 312.105, -92.548],
                [33.568, 94.588, 138.916, -78.836],
                [312.105, 138.916, 1593.685, -397.688],
                [-92.548, -78.836, -397.688, 373.296]],
        "LRG1": [[16.465, -4.623, 22.335, -15.566],
                 [-4.623, 82.200, -98.914, -2.134],
                 [22.335, -98.914, 531.969, 7.980],
                 [-15.566, -2.134, 7.980, 233.091]],
        "LRG2": [[16.959, -7.071, 20.510, -23.393],
                 [-7.071, 160.168, -99.043, -65.069],
                 [20.510, -99.043, 640.715, 42.260],
                 [-23.393, -65.069, 42.260, 282.367]],
        "LRG3": [[12.931, -5.750, 29.098, -15.028],
                 [-5.750, 54.702, 9.815, -29.289],
                 [29.098, 9.815, 574.964, -85.610],
                 [-15.028, -29.289, -85.610, 200.943]],
        "ELG2": [[28.971, -30.610, 63.764, 9.913],
                 [-30.610, 201.277, -668.287, -474.494],
                 [63.764, -668.287, 3478.430, 2104.237],
                 [9.913, -474.494, 2104.237, 1708.384]],
        "QSO": [[43.061, -22.381, 60.993, -26.809],
                [-22.381, 186.535, -197.303, -60.061],
                [60.993, -197.303, 1471.821, -36.968],
                [-26.809, -60.061, -36.968, 423.424]],
    },
}


def desi_syst_cov(analysis, tracer):
    """Fixed systematic covariance of one tracer bin, or None where DESI gives none.

    bao: 2x2 in (ln D_H/r_d, ln D_M/r_d), or 1x1 for the isotropic bins. shapefit: 4x4 in
    (ln qiso, ln qap, ln f_sigmar, m).
    """
    if analysis not in DESI_SYST_COV:
        raise ValueError(f"analysis must be one of {sorted(DESI_SYST_COV)}; got {analysis!r}.")
    table = DESI_SYST_COV[analysis].get(tracer)
    return None if table is None else 1e-6 * np.array(table, dtype=float)


def add_desi_syst(cov, analysis, tracer, values):
    """Statistical covariance (..., n, n) -> total, in the units of ``values``.

    ``values`` (..., n) turn the fractional table into absolute errors. bao: the distances
    (D_H/r_d, D_M/r_d), or (D_V/r_d,) for an isotropic bin. shapefit: (qiso, qap, f_sigmar, 1).
    A bin without an entry is returned unchanged.
    """
    cov = np.asarray(cov, dtype=float)
    syst = desi_syst_cov(analysis, tracer)
    if syst is None:
        return cov
    values = np.asarray(values, dtype=float)
    if cov.shape[-2:] != syst.shape or values.shape[-1] != syst.shape[0]:
        raise ValueError(f"{analysis} {tracer} needs {syst.shape[0]} quantities; got a covariance "
                         f"of shape {cov.shape} and values of shape {values.shape}.")
    return cov + syst * values[..., :, None] * values[..., None, :]
