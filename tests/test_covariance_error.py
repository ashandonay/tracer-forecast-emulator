"""`util.covariance_layout` / `emulator_covariance_error`: the 'cov' selection metric.

The sigma score sees only the sigma targets. The covariance error scores sigma and
rho together, through the eigenvalues of C_true^-1 C_pred, in the same log10-ratio
units. These pin that it reduces to the per-row sigma score when rho is exact and
zero, that rho counts in the way the covariance says it should, that a predicted
matrix that is not positive definite scores inf, and that a target layout which is
not a covariance is refused rather than guessed at.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import util

BAO = ["sigma_DH_over_rd", "sigma_DM_over_rd", "rho_DH_DM"]
SHAPEFIT = ["sigma_qiso", "sigma_qap", "sigma_f_sigmar", "sigma_m",
            "rho_qiso_qap", "rho_qiso_f_sigmar", "rho_qiso_m",
            "rho_qap_f_sigmar", "rho_qap_m", "rho_f_sigmar_m"]


def test_layouts_of_the_real_target_sets():
    assert util.covariance_layout(BAO) == ([0, 1], [(2, 0, 1)])
    assert util.covariance_layout(SHAPEFIT) == (
        [0, 1, 2, 3], [(4, 0, 1), (5, 0, 2), (6, 0, 3), (7, 1, 2), (8, 1, 3), (9, 2, 3)])
    assert util.covariance_layout(["sigma_DV_over_rd"]) == ([0], [])


def test_targets_that_are_not_a_covariance_give_none():
    assert util.covariance_layout(["qiso", "qap", "f_sigmar", "m"]) is None
    assert util.covariance_layout(["sigma_DH_over_rd", "sigma_DM_over_rd",
                                   "sigma_DV_over_rd"]) is None
    with pytest.raises(ValueError, match="not a sigma/rho covariance"):
        util.emulator_covariance_error(np.ones((1, 4)), np.ones((1, 4)),
                                       ["qiso", "qap", "f_sigmar", "m"])


def test_rho_that_does_not_match_the_sigmas_raises():
    with pytest.raises(ValueError, match="upper triangle"):
        util.covariance_layout(["sigma_qiso", "sigma_qap", "sigma_m", "rho_qiso_m",
                                "rho_qiso_qap", "rho_qap_m"])


def test_exact_zero_rho_reduces_to_the_per_row_sigma_score():
    rng = np.random.default_rng(0)
    true = np.column_stack([rng.uniform(0.01, 1, (50, 4)), np.zeros((50, 6))])
    pred = true.copy()
    pred[:, :4] *= rng.uniform(0.8, 1.25, (50, 4))
    expected = np.mean(np.abs(np.log10(pred[:, :4] / true[:, :4])), axis=1)
    np.testing.assert_allclose(util.emulator_covariance_error(pred, true, SHAPEFIT),
                               expected, rtol=1e-10)


def test_single_sigma_is_the_log_ratio():
    true = np.array([[0.5], [2.0]])
    pred = np.array([[0.55], [1.6]])
    np.testing.assert_allclose(
        util.emulator_covariance_error(pred, true, ["sigma_DV_over_rd"]),
        np.abs(np.log10(pred[:, 0] / true[:, 0])), rtol=1e-12)


def test_a_common_scale_on_every_sigma_is_its_log_regardless_of_rho():
    true = np.array([[0.3, 0.7, -0.6], [1.0, 1.0, 0.9]])
    pred = true.copy()
    pred[:, :2] *= 1.05
    np.testing.assert_allclose(util.emulator_covariance_error(pred, true, BAO),
                               np.log10(1.05), rtol=1e-10)
    np.testing.assert_allclose(util.emulator_covariance_error(true, true, BAO), 0, atol=1e-12)


def test_rho_error_alone_scores_through_the_eigenvalues():
    # Equal sigmas, true rho 0, predicted rho r: the ratios are 1 + r and 1 - r.
    r = 0.1
    true = np.array([[1.0, 1.0, 0.0]])
    pred = np.array([[1.0, 1.0, r]])
    expected = (abs(np.log10(1 + r)) + abs(np.log10(1 - r))) / 4
    np.testing.assert_allclose(util.emulator_covariance_error(pred, true, BAO), expected,
                               rtol=1e-10)


def test_the_same_rho_error_costs_more_near_a_singular_true_matrix():
    near_singular = util.emulator_covariance_error(
        np.array([[1.0, 1.0, 0.96]]), np.array([[1.0, 1.0, 0.95]]), BAO)
    uncorrelated = util.emulator_covariance_error(
        np.array([[1.0, 1.0, 0.01]]), np.array([[1.0, 1.0, 0.0]]), BAO)
    assert near_singular[0] > 5 * uncorrelated[0]


def test_a_predicted_matrix_that_is_not_positive_definite_scores_inf():
    # Each rho is inside (-1, 1) but together they are inconsistent.
    names = ["sigma_a", "sigma_b", "sigma_c", "rho_a_b", "rho_a_c", "rho_b_c"]
    true = np.array([[1.0, 1.0, 1.0, 0.5, 0.5, 0.5],
                     [1.0, 1.0, 1.0, 0.5, 0.5, 0.5]])
    pred = np.array([[1.0, 1.0, 1.0, 0.9, 0.9, -0.9],
                     [1.0, 1.0, 1.0, 0.5, 0.5, 0.5]])
    err = util.emulator_covariance_error(pred, true, names)
    assert np.isinf(err[0]) and err[1] == pytest.approx(0, abs=1e-12)


def test_rows_without_a_valid_true_matrix_are_nan_not_scored():
    names = ["sigma_a", "sigma_b", "sigma_c", "rho_a_b", "rho_a_c", "rho_b_c"]
    true = np.array([[1.0, 1.0, 1.0, 0.9, 0.9, -0.9],
                     [1.0, np.nan, 1.0, 0.5, 0.5, 0.5],
                     [1.0, 1.0, 1.0, 0.5, 0.5, 0.5]])
    pred = np.array([[1.0, 1.0, 1.0, 0.5, 0.5, 0.5],
                     [1.0, 1.0, 1.0, 0.5, 0.5, 0.5],
                     [1.0, 1.0, np.nan, 0.5, 0.5, 0.5]])
    err = util.emulator_covariance_error(pred, true, names)
    assert np.isnan(err[0]) and np.isnan(err[1]) and np.isinf(err[2])
