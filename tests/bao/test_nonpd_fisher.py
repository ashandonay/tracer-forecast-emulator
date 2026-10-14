"""bao/§132: the Fourier Fisher reduction refuses, rather than patches, a Fisher
that is not positive definite.

`_regularize_fisher_matrix` used to add a diagonal jitter of |min eigenvalue|,
and `_cov_q_from_fisher_matrix` fell back to `pinv`. bao/§131 found neither
had ever fired on a label; they are gone in favour of the guard shared with
shapefit (`desilike_emulator.fisher_guard`). These pin the refusal, that a
healthy bao-shaped Fisher -- condition number ~1e18 -- still passes, and that
the label worker turns a refusal into a failed sample. No likelihood is built.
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

from desilike_emulator.bao import fourier_space as fs  # noqa: E402

NAMES = ["qpar", "qper", "b1", "al0_0", "al2_0"]


def _fisher(min_eig, seed=0):
    """A 5x5 symmetric matrix with eigenvalues (min_eig, 1, 2, 3, 4)."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    return Q @ np.diag([min_eig, 1.0, 2.0, 3.0, 4.0]) @ Q.T


def test_regularization_and_pinv_are_gone():
    assert not hasattr(fs, "_regularize_fisher_matrix")
    assert fs.NonPositiveFisher.__module__ == "desilike_emulator.fisher_guard"


@pytest.mark.parametrize("min_eig", [-6.1e-2, -1e-6])
def test_non_positive_definite_fisher_is_refused(min_eig):
    """Before §132 this returned a covariance, jittered by |min_eig|."""
    with pytest.raises(fs.NonPositiveFisher, match="not positive definite"):
        fs._cov_q_from_fisher_matrix(_fisher(min_eig), NAMES)


def test_healthy_bao_fisher_passes_unchanged():
    """The al* prior floors bao's Fisher at 1e-8 against q directions at ~1e10
    (bao/§131). No ratio cut, so it passes, and the qiso path keeps working."""
    F = np.diag([3e10, 2e10, 5e2, 1e-8, 1e-8])
    F[0, 1] = F[1, 0] = 1e10
    F[0, 2] = F[2, 0] = 1e5
    cov = fs._cov_q_from_fisher_matrix(F, NAMES)
    np.testing.assert_allclose(cov, np.linalg.inv(F)[:2, :2], rtol=1e-9)
    iso = fs._cov_q_from_fisher_matrix(F[1:, 1:], ["qiso", *NAMES[2:]], ["qiso"])
    np.testing.assert_allclose(iso, np.linalg.inv(F[1:, 1:])[:1, :1], rtol=1e-9)


def test_the_reduction_refuses_a_non_positive_definite_data_covariance(monkeypatch):
    """`_q_fisher_from_bao_likelihood_info` checks the likelihood's covariance
    after desilike's Fisher has run, even when that Fisher looks healthy."""
    import desilike

    class _Like:
        covariance = _fisher(-15.5)

    class _Fisher:
        def __init__(self, likelihood):
            pass

        def __call__(self, **params):
            return type("R", (), {"_hessian": -_fisher(1e-8),
                                  "names": lambda self: NAMES})()

    monkeypatch.setattr(desilike, "Fisher", _Fisher)
    with pytest.raises(fs.NonPositiveFisher, match="data covariance"):
        fs._q_fisher_from_bao_likelihood_info({"likelihood": _Like(), "params": {}})

    _Like.covariance = _fisher(15.5)
    F_q = fs._q_fisher_from_bao_likelihood_info({"likelihood": _Like(), "params": {}})
    assert F_q.shape == (2, 2)


def test_the_label_worker_turns_it_into_a_failed_sample(monkeypatch):
    def _raise(args_tuple):
        fs._cov_q_from_fisher_matrix(_fisher(-6.1e-2), NAMES)
    monkeypatch.setattr(fs, "fisher_sigma_task", _raise)
    task = ({"N_tracers": 1.0}, "LRG2", None, None, None, None, None, "dr1", True, 0.30)
    out = fs._worker_run_fisher_sigma(task)
    assert out[0] is None and out[1] is None
    assert "NonPositiveFisher" in out[2]
