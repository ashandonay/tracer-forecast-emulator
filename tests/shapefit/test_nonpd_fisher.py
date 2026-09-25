"""shapefit/§167: a Fisher matrix that is not positive definite is rejected, not patched.

The reduction used to add a diagonal jitter of |min eigenvalue| and carry on,
which turned 1.3% of the LRG2 v4 labels into sigma ~ 1e4 with every rho at +-1.
These pin the refusal and that the covar worker turns it into a failed sample
(which the generator replaces), cheaply -- no likelihood is built.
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

from desilike_emulator.shapefit import fourier_space as fs  # noqa: E402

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


@pytest.mark.parametrize("min_eig", [-6.1e-2, -1e-12, 0.0, 1e-14])
def test_non_positive_definite_fisher_is_refused(min_eig):
    with pytest.raises(fs.NonPositiveFisher, match="not positive definite"):
        fs._cov_keep_from_fisher_matrix(_fisher(min_eig), NAMES, NAMES[:4])


def test_the_covar_worker_turns_it_into_a_failed_sample(monkeypatch):
    def _raise(args_tuple):
        fs._positive_definite_fisher(_fisher(-6.1e-2))
    monkeypatch.setattr(fs, "covar_task", _raise)
    sample, targets, tb = fs._worker_run_fisher_targets(({"N_tracers": 1.0},))
    assert sample is None and targets is None
    assert "NonPositiveFisher" in tb
