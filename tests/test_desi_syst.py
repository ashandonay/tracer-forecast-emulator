"""DESI's systematic covariance (`desi_syst`): DESI's BAO budget, and the ShapeFit table in N_tracers."""
from __future__ import annotations

import numpy as np
import pytest

from tracer_forecast_emulator.desi_syst import add_desi_syst, desi_syst_cov, shapefit_table
from tracer_forecast_emulator.util import ntracers, ntracers_range, tracers_for

SHAPEFIT_BINS = list(tracers_for("shapefit"))
BAO_BINS = [t for t in tracers_for("bao") if t != "Lya_QSO"]


@pytest.mark.parametrize("tracer", BAO_BINS)
def test_bao_is_desis_stated_budget(tracer):
    cov = desi_syst_cov("bao", tracer)
    if tracer in ("BGS", "QSO"):
        np.testing.assert_allclose(cov, [[0.00245 ** 2]])
        return
    # Back to qiso = D_H^(1/3) D_M^(2/3) and qap = D_H / D_M.
    jac = np.array([[1 / 3, 2 / 3], [1.0, -1.0]])
    np.testing.assert_allclose(jac @ cov @ jac.T, np.diag([0.00245 ** 2, 0.003 ** 2]), atol=1e-18)


def test_shapefit_table_covers_every_bin_and_count():
    assert set(shapefit_table()) == set(SHAPEFIT_BINS)
    for tracer, (grid, covs) in shapefit_table().items():
        assert np.all(np.diff(grid) > 0)
        np.testing.assert_allclose(grid[[0, -1]], ntracers_range(tracer), rtol=1e-6)
        sigma = np.sqrt(np.einsum("nii->ni", covs))
        corr = covs / (sigma[:, :, None] * sigma[:, None, :])
        assert np.linalg.eigvalsh(corr).min() > -1e-4


@pytest.mark.parametrize("tracer", SHAPEFIT_BINS)
def test_shapefit_interpolates_in_the_count(tracer):
    grid, covs = shapefit_table()[tracer]
    np.testing.assert_allclose(desi_syst_cov("shapefit", tracer, grid), covs, rtol=1e-9, atol=1e-15)
    middle = desi_syst_cov("shapefit", tracer, np.sqrt(grid[3] * grid[4]))
    np.testing.assert_allclose(middle, 0.5 * (covs[3] + covs[4]), rtol=1e-9, atol=1e-15)
    np.testing.assert_array_equal(desi_syst_cov("shapefit", tracer, grid[-1] * 10), covs[-1])
    assert desi_syst_cov("shapefit", tracer, np.full((2, 3), grid[5])).shape == (2, 3, 4, 4)


@pytest.mark.parametrize("tracer", SHAPEFIT_BINS)
def test_shapefit_systematic_part_outlasts_the_statistical_one(tracer):
    """Ten times the tracers leaves most of it, where noise-limited variances fall tenfold or more."""
    n = ntracers(tracer, "dr1")
    few, many = (np.diag(desi_syst_cov("shapefit", tracer, x)) for x in (0.25 * n, 2.5 * n))
    assert np.all(many > 0.15 * few)


def test_add_desi_syst_scales_with_the_values_and_batches():
    values, n = np.array([[1.0, 1.0, 0.45, 1.0], [0.98, 1.03, 0.4, 1.0]]), np.array([4e5, 1e6])
    stat = np.stack([np.diag([4e-4, 2e-3, 1e-3, 2e-3])] * 2)
    added = add_desi_syst(stat, "shapefit", "QSO", values, N_tracers=n) - stat
    for k in range(2):
        np.testing.assert_allclose(added[k], desi_syst_cov("shapefit", "QSO", n[k]) * np.outer(values[k], values[k]),
                                   rtol=1e-9, atol=1e-16)
    bao = np.diag([0.3, 0.05])
    np.testing.assert_allclose(add_desi_syst(bao, "bao", "LRG2", [20.0, 17.0]) - bao,
                               desi_syst_cov("bao", "LRG2") * np.outer([20.0, 17.0], [20.0, 17.0]), rtol=1e-9)


def test_missing_bin_is_unchanged_and_bad_input_raises():
    stat = np.eye(2)
    np.testing.assert_array_equal(add_desi_syst(stat, "bao", "Lya_QSO", [8.5, 39.7]), stat)
    with pytest.raises(ValueError, match="needs 1 quantities"):
        add_desi_syst(stat, "bao", "QSO", [12.8, 30.4])
    with pytest.raises(ValueError, match="depends on N_tracers"):
        desi_syst_cov("shapefit", "QSO")
    with pytest.raises(ValueError, match="must be positive"):
        desi_syst_cov("shapefit", "QSO", 0.0)
    with pytest.raises(ValueError, match="analysis must be"):
        desi_syst_cov("full_shape", "QSO")
