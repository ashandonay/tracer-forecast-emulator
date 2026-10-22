"""The shared Fisher guard (`tracer_forecast_emulator.fisher_guard`, bao/§132, shapefit/§171).

A Gaussian Fisher is J^T P J plus the prior precision, so it can only go
negative through a data covariance that is not positive definite
(shapefit/§167). The guard tests that covariance, with no threshold, and the
Cholesky solve raises rather than falling back to pinv or a jitter. Cheap: no
likelihood is built.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tracer_forecast_emulator import fisher_guard as fg  # noqa: E402


def _sym(eigs, seed=0):
    """A symmetric matrix with the given eigenvalues."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(len(eigs), len(eigs))))
    return Q @ np.diag(eigs) @ Q.T


class _Likelihood:
    def __init__(self, covariance):
        self.covariance = covariance


# Row 89 of shapefit's LRG2 v4 covariance had its worst eigenvalue at -48.6
# against a largest of 2.1e6 (shapefit/§167); healthy row 37's smallest was +84.8.
@pytest.mark.parametrize("min_eig", [-48.6, -1e-9])
def test_covariance_with_a_negative_eigenvalue_is_refused(min_eig):
    C = _sym([min_eig, 84.8, 1e3, 1e5, 2.1e6])
    with pytest.raises(fg.NonPositiveFisher, match="data covariance is not positive definite"):
        fg.require_positive_definite_covariance(_Likelihood(C))


def test_covariance_with_a_zero_eigenvalue_is_refused():
    # Diagonal, so the zero is exact: the boundary belongs to the rejected side.
    with pytest.raises(fg.NonPositiveFisher):
        fg.require_positive_definite_covariance(_Likelihood(np.diag([0.0, 1.0, 2.0])))


def test_positive_definite_covariance_passes_with_no_threshold():
    # Any positive eigenvalue passes, however small relative to the largest.
    fg.require_positive_definite_covariance(_Likelihood(_sym([1e-6, 15.5, 1e4, 2e8])))


def test_the_matrix_level_check_names_the_matrix():
    """`require_positive_definite` is the test the likelihood version runs; bao's
    config frame calls it on its hand-built xi covariance (bao/§133)."""
    fg.require_positive_definite(_sym([1e-6, 15.5, 1e4]))
    with pytest.raises(fg.NonPositiveFisher, match="xi covariance is not positive definite"):
        fg.require_positive_definite(_sym([-1e-9, 15.5, 1e4]), "xi covariance")
    # eigvalsh would raise LinAlgError ("did not converge") instead.
    with pytest.raises(fg.NonPositiveFisher, match="xi covariance is not finite"):
        fg.require_positive_definite(np.diag([np.nan, 1.0]), "xi covariance")


def test_a_likelihood_without_a_covariance_is_an_error_not_a_pass():
    with pytest.raises(TypeError, match="no data covariance"):
        fg.require_positive_definite_covariance(object())


def test_fisher_matrix_checks_the_covariance_after_the_fisher_runs(monkeypatch):
    """desilike sets `covariance` in initialize, which the Fisher call
    triggers, so the check must come after it."""
    import desilike

    calls = []

    class _Result:
        _hessian = -np.eye(2)

        def names(self):
            return ["a", "b"]

    class _Fisher:
        def __init__(self, likelihood):
            self.likelihood = likelihood

        def __call__(self, **params):
            calls.append(params)
            self.likelihood.covariance = self.likelihood._pending
            return _Result()

    monkeypatch.setattr(desilike, "Fisher", _Fisher)

    good = _Likelihood(None)
    good._pending = np.eye(3)
    F, names = fg.fisher_matrix(good, {"a": 1.0})
    np.testing.assert_array_equal(F, np.eye(2))
    assert names == ["a", "b"] and calls == [{"a": 1.0}]

    bad = _Likelihood(None)
    bad._pending = np.diag([-1.0, 1.0, 1.0])
    with pytest.raises(fg.NonPositiveFisher):
        fg.fisher_matrix(bad, {})


def test_reduction_matches_the_direct_inverse():
    names = ["q1", "q2", "n1", "n2", "n3"]
    F = _sym([6.4e-3, 1.0, 2.0, 3.0, 4.0])
    cov = fg.cov_keep_from_fisher(F, names, ["q1", "q2"])
    np.testing.assert_allclose(cov, np.linalg.inv(F)[:2, :2], rtol=1e-10)


def test_bao_shaped_fisher_passes_far_below_shapefits_old_ratio_cut():
    """bao/§131: desilike's N(0, 1e4) prior on the al* broadband nodes floors
    the Fisher at 1e-8 while the q directions reach 1e10 -- min/max 1e-18,
    which shapefit's 1e-12 ratio cut would have rejected."""
    Fq = np.array([[3e10, 1e10], [1e10, 2e10]])
    F = np.zeros((5, 5))
    F[:2, :2] = Fq
    F[2:, 2:] = np.diag([1e-8, 1e-8, 1e-8])
    cov = fg.cov_keep_from_fisher(F, ["qpar", "qper", "al0", "al1", "al2"], ["qpar", "qper"])
    np.testing.assert_allclose(cov, np.linalg.inv(Fq), rtol=1e-12)


@pytest.mark.parametrize("min_eig", [-6.1e-2, -1e-6])
def test_non_positive_definite_fisher_raises_instead_of_pinv(min_eig):
    names = ["q1", "q2", "n1", "n2", "n3"]
    with pytest.raises(fg.NonPositiveFisher, match="Fisher matrix is not positive definite"):
        fg.cov_keep_from_fisher(_sym([min_eig, 1.0, 2.0, 3.0, 4.0]), names, ["q1", "q2"])
