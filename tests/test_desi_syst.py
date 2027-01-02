"""DESI's fixed systematic covariance (`desi_syst`): a valid table, added the same way for both analyses."""
from __future__ import annotations

import numpy as np
import pytest

from tracer_forecast_emulator.desi_syst import DESI_SYST_COV, add_desi_syst, desi_syst_cov
from tracer_forecast_emulator.util import tracers_for

ENTRIES = [(a, t) for a, table in DESI_SYST_COV.items() for t in table]


def _values(analysis, n):
    return np.array([2.0, 3.0, 0.4, 1.0])[:n] if analysis == "shapefit" else np.array([20.0, 15.0])[:n]


def test_every_forecast_bin_has_an_entry():
    assert set(DESI_SYST_COV["shapefit"]) == set(tracers_for("shapefit"))
    assert set(tracers_for("bao")) - set(DESI_SYST_COV["bao"]) <= {"Lya_QSO"}


@pytest.mark.parametrize("analysis, tracer", ENTRIES)
def test_table_is_a_covariance(analysis, tracer):
    cov = desi_syst_cov(analysis, tracer)
    assert cov.shape == ((4, 4) if analysis == "shapefit" else
                         (1, 1) if tracer in ("BGS", "QSO") else (2, 2))
    np.testing.assert_array_equal(cov, cov.T)
    # ELG2's BAO block is singular by construction; 1e-9 is the table's rounding.
    assert np.linalg.eigvalsh(cov).min() > -1e-9


@pytest.mark.parametrize("analysis, tracer", ENTRIES)
def test_systematic_part_does_not_shrink_with_the_statistical_one(analysis, tracer):
    n = len(DESI_SYST_COV[analysis][tracer])
    values = _values(analysis, n)
    stat = np.diag((0.02 * values) ** 2)
    added = add_desi_syst(stat, analysis, tracer, values) - stat
    fewer_errors = np.stack([stat / 4, stat / 100])       # batched: 4 and 100 times the tracers
    np.testing.assert_allclose(add_desi_syst(fewer_errors, analysis, tracer, values) - fewer_errors,
                               np.stack([added, added]), rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(added, desi_syst_cov(analysis, tracer) * np.outer(values, values),
                               rtol=1e-9, atol=1e-15)


def test_missing_bin_is_unchanged_and_wrong_shapes_raise():
    stat = np.eye(2)
    np.testing.assert_array_equal(add_desi_syst(stat, "bao", "Lya_QSO", [8.5, 39.7]), stat)
    with pytest.raises(ValueError, match="needs 1 quantities"):
        add_desi_syst(stat, "bao", "QSO", [12.8, 30.4])
    with pytest.raises(ValueError, match="analysis must be"):
        desi_syst_cov("full_shape", "QSO")
