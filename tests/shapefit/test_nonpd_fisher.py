"""A Fisher matrix that is not positive definite is rejected, not patched.

A diagonal jitter of |min eigenvalue| turns 1.3% of the LRG2 v4 labels into
sigma ~ 1e4 with every rho at +-1. The test sits on the cause, the data
covariance, in the guard shared with bao
(`tracer_forecast_emulator.fisher_guard`). The fast tests pin the refusal and that the
covar worker turns it into a failed sample (which the generator replaces); the
slow ones rebuild a degenerate v4 row, and check that a healthy covar/v1 row
still gets its stored label.
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest


pytest.importorskip("desilike",
                    reason="needs the emulator env (~/miniconda3/envs/emulator/bin/python)")

from tracer_forecast_emulator.shapefit import fourier_space as fs  # noqa: E402

NAMES = ["qiso", "qap", "df", "dm", "b1p"]


def _fisher(min_eig):
    """A 5x5 symmetric matrix with eigenvalues (min_eig, 1, 2, 3, 4)."""
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    return Q @ np.diag([min_eig, 1.0, 2.0, 3.0, 4.0]) @ Q.T


def test_positive_definite_fisher_passes_and_matches_the_direct_inverse():
    F = _fisher(6.4e-3)
    cov = fs._cov_keep_from_fisher_matrix(F, NAMES, NAMES[:4])
    np.testing.assert_allclose(cov, np.linalg.inv(F)[:4, :4], rtol=1e-10)


@pytest.mark.parametrize("min_eig", [-6.1e-2, -1e-6])
def test_non_positive_definite_fisher_is_refused(min_eig):
    with pytest.raises(fs.NonPositiveFisher, match="not positive definite"):
        fs._cov_keep_from_fisher_matrix(_fisher(min_eig), NAMES, NAMES[:4])


def test_the_reduction_refuses_a_non_positive_definite_data_covariance(monkeypatch):
    """`_sf_fisher_reduction` goes through the shared `fisher_matrix`, which
    checks the likelihood's covariance once the Fisher has run."""
    import desilike

    class _Like:
        covariance = _fisher(-48.6)

    class _Fisher:
        def __init__(self, likelihood):
            pass

        def __call__(self, **params):
            # A healthy Fisher: only the covariance is broken.
            return type("R", (), {"_hessian": -_fisher(6.4e-3),
                                  "names": lambda self: NAMES})()

    monkeypatch.setattr(desilike, "Fisher", _Fisher)
    with pytest.raises(fs.NonPositiveFisher, match="data covariance"):
        fs._sf_fisher_reduction({"likelihood": _Like(), "params": {},
                                 "f_sigmar_fid": 0.45})


def test_the_covar_worker_turns_it_into_a_failed_sample(monkeypatch):
    def _raise(args_tuple):
        fs._cov_keep_from_fisher_matrix(_fisher(-6.1e-2), NAMES, NAMES[:4])
    monkeypatch.setattr(fs, "covar_task", _raise)
    sample, targets, tb = fs._worker_run_fisher_targets(({"N_tracers": 1.0},))
    assert sample is None and targets is None
    assert "NonPositiveFisher" in tb


_PARAMS = ["N_tracers", "omega_cdm", "omega_b", "h", "ln10A_s", "n_s"]

# A degenerate LRG2 draw, from covar/old_v4 (dr1/base), whose stored sigmas were
# ~1e4: inputs in _PARAMS order.
_DEGENERATE_X = [971828.3625557488, 0.7714624707676923, 0.02292147702632664,
                 0.9659888720873471, 2.9638839854829673, 0.9620861938439114]

# Row 23 of covar/v1 LRG2_train (dr1/base), as stored: a healthy row at similar
# Omega_m. Inputs in _PARAMS order, targets in fs.TARGET_NAMES order.
_HEALTHY_X = [250561.20475543503, 0.39797878030957173, 0.02307466399570218,
              0.6906520320902201, 2.398135031864376, 1.016188344283439]
_HEALTHY_Y = [0.162039541185989, 0.1206139600325463, 0.30714711277531936,
              0.16512918861710452, -0.40408562245284846, 0.598595943176557,
              -0.8268537696912807, -0.10832321258370645, 0.26031087462098623,
              -0.3705092706663461]


def _label_task(x):
    """The task `generate_covar_data` builds for the inputs `x`."""
    import argparse
    from tracer_forecast_emulator.shapefit import generate_covar_data as gcd

    ns = argparse.Namespace(tracer_bin="LRG2", data_release="dr1", zrange=None,
                            z_eff=None, cosmo_model="base", area=None)
    zrange, z_eff, param_defaults, area = gcd._task_inputs(ns)
    _, make_task = gcd._backend(ns, zrange, z_eff, param_defaults, area)
    return make_task(dict(zip(_PARAMS, x)))


@pytest.mark.slow
def test_degenerate_row_is_caught_by_the_data_covariance():
    """The cause test alone catches a degenerate row. Its covariance on
    the full k <= 0.2 range has negative eigenvalues, so with the fit range
    held there the refusal comes from the covariance check, before any
    Cholesky."""
    sample, tracer, zrange, z_eff, param_defaults, area, release = _label_task(_DEGENERATE_X)[:7]
    with pytest.raises(fs.NonPositiveFisher, match="data covariance"):
        fs.run_fisher(sample, tracer_bin=tracer, zrange=zrange, z_eff=z_eff,
                      param_defaults=param_defaults, area=area,
                      data_release=release, coords="theta", loop_tau=None)


@pytest.mark.slow
def test_degenerate_row_is_labeled_at_the_loop_valid_kmax():
    """The label path ends the row's fit range where its loop budget runs out,
    short of where the covariance fails, and labels it."""
    out = fs.covar_task(_label_task(_DEGENERATE_X))
    assert out["kmax_eff"] < 0.1
    vals = np.array([out[t] for t in fs.TARGET_NAMES])
    assert np.all(np.isfinite(vals))
    assert np.all(vals[:4] > 0) and np.all(np.abs(vals[4:]) < 1)


@pytest.mark.slow
def test_healthy_row_still_reproduces_its_label():
    """The generator's own task gives a healthy row the label stored in
    covar/v1. A tolerance check; the bit-exact check is the regression harness."""
    out = fs.covar_task(_label_task(_HEALTHY_X))
    np.testing.assert_allclose([out[t] for t in fs.TARGET_NAMES], _HEALTHY_Y, rtol=1e-3)
