"""shapefit/§167, §171: a Fisher matrix that is not positive definite is rejected, not patched.

The reduction used to add a diagonal jitter of |min eigenvalue| and carry on,
which turned 1.3% of the LRG2 v4 labels into sigma ~ 1e4 with every rho at +-1.
§167 refused it on a min/max eigenvalue ratio; §171 moved the test onto the
cause, the data covariance, in the guard shared with bao
(`tracer_forecast_emulator.fisher_guard`). The fast tests pin the refusal and that the
covar worker turns it into a failed sample (which the generator replaces); the
slow one rebuilds v4 rows and checks the covariance test still catches them.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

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


# covar/old_v4 LRG2_train rows (dr1/base, windowed), as stored: x in the
# dataset's param_names order, and the first four targets (sigma_qiso, sigma_qap,
# sigma_f_sigmar, sigma_m). Row 89 is one of S167's degenerate rows; row 37 is
# the healthy row at similar Omega_m that S167 rebuilt.
_V4_PARAMS = ["N_tracers", "omega_cdm", "omega_b", "h", "ln10A_s", "n_s"]
_V4_ROWS = {
    37: ([572374.9382054249, 0.7106770541679793, 0.02297092815789497,
          0.9264337541988545, 2.4941631504179687, 0.9316643228727086],
         [0.165417806706214, 0.11189058358232923, 0.15558111484416523,
          0.17025294839285482]),
    89: ([971828.3625557488, 0.7714624707676923, 0.02292147702632664,
          0.9659888720873471, 2.9638839854829673, 0.9620861938439114],
         [30467.029470227775, 42237.88254772431, 50478.839584123416,
          34310.397833746545]),
}


def _v4_task(row):
    import argparse
    from tracer_forecast_emulator.shapefit import generate_covar_data as gcd

    ns = argparse.Namespace(tracer_bin="LRG2", data_release="dr1", zrange=None,
                            z_eff=None, cosmo_model="base", area=None,
                            windowed=True, fixed_template=False)
    zrange, z_eff, param_defaults, area = gcd._task_inputs(ns)
    _, make_task = gcd._backend(ns, zrange, z_eff, param_defaults, area)
    return make_task(dict(zip(_V4_PARAMS, _V4_ROWS[row][0])))


@pytest.mark.slow
def test_v4_degenerate_row_is_caught_by_the_data_covariance():
    """S171: the cause test alone catches what S167's ratio test caught. Row
    89's fit-range covariance has negative eigenvalues (S167 point 2), so the
    refusal comes from the covariance check, before any Cholesky."""
    with pytest.raises(fs.NonPositiveFisher, match="data covariance"):
        fs.covar_task(_v4_task(89))


@pytest.mark.slow
def test_v4_healthy_row_still_reproduces_its_label():
    """Row 37 passes. Its label moved by at most 2e-4 since v4 (S170), so this
    is a tolerance check; the bit-exact check is the regression harness."""
    out = fs.covar_task(_v4_task(37))
    got = [out[t] for t in fs.TARGET_NAMES[:4]]
    np.testing.assert_allclose(got, _V4_ROWS[37][1], rtol=1e-3)
