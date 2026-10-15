"""Fisher reduction shared by the bao and shapefit pipelines.

desilike's Gaussian Fisher is J^T P J plus the prior precision, so it can go
negative only through the data covariance. The guard tests that covariance
directly, with no threshold: `NonPositiveFisher` if it has an eigenvalue <= 0.
The Cholesky reduction raises the same error if it fails; nothing is
regularized. The label workers turn the error into a failed sample and the
generators draw a replacement (bao/§132, shapefit/§171). bao's config frame
builds its Fisher by hand and calls `require_positive_definite` on its ξ
covariance directly (bao/§133).
"""
from __future__ import annotations

from typing import List, Mapping, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve


class NonPositiveFisher(ValueError):
    """The data covariance, or the Fisher matrix built from it, is not positive
    definite. The generators count it as a failed sample and draw a
    replacement, as for the Omega_m cut."""


def _eig_summary(eig: np.ndarray) -> str:
    n_bad = int(np.sum(eig <= 0))
    return (f"min eigenvalue {eig[0]:.3e}, max {eig[-1]:.3e}, "
            f"{n_bad} of {eig.size} <= 0")


def require_positive_definite(C, what: str = "data covariance") -> None:
    """Raise `NonPositiveFisher` if the symmetric part of ``C`` has an
    eigenvalue <= 0, or any entry that is not finite. No threshold. ``what``
    names the matrix in the message."""
    C = np.asarray(C, dtype=np.float64)
    if not np.all(np.isfinite(C)):
        raise NonPositiveFisher(
            f"{what} is not finite ({int(np.sum(~np.isfinite(C)))} of {C.size} "
            "entries NaN or inf)")
    eig = np.linalg.eigvalsh(0.5 * (C + C.T))
    if not eig[0] > 0:
        raise NonPositiveFisher(
            f"{what} is not positive definite ({_eig_summary(eig)}), "
            "so the Fisher matrix built from it is not a Fisher matrix")


def require_positive_definite_covariance(likelihood) -> None:
    """Raise `NonPositiveFisher` if the data covariance ``likelihood`` holds has
    an eigenvalue <= 0.

    This is the fit-range covariance, the one the likelihood inverts into the
    precision the Fisher uses. thecov's "Covariance matrix is not positive
    definite" warning runs on the full kernel grid before that slice, so it is
    not this test (bao/§131). Must be called after the likelihood has run,
    since desilike sets ``covariance`` in ``initialize``."""
    C = getattr(likelihood, "covariance", None)
    if C is None:
        raise TypeError(
            f"{type(likelihood).__name__} holds no data covariance to check; "
            "the Fisher guard needs a Gaussian likelihood built from one")
    require_positive_definite(C)


def fisher_matrix(likelihood, params: Mapping) -> Tuple[np.ndarray, List[str]]:
    """desilike's Fisher matrix of ``likelihood`` at ``params``, over every
    varied parameter, with the names in matrix order.

    Raises `NonPositiveFisher` if the data covariance it is built from is not
    positive definite."""
    from desilike import Fisher

    result = Fisher(likelihood)(**params)
    require_positive_definite_covariance(likelihood)
    F = -np.asarray(result._hessian, dtype=np.float64)
    return F, [str(p) for p in result.names()]


def cov_keep_from_fisher(
    F_matrix: np.ndarray,
    all_names: List[str],
    keep_names: List[str],
) -> np.ndarray:
    """Marginalized covariance of ``keep_names`` from a full Fisher matrix
    (Cholesky Schur solve; marginalizes every other parameter in it).

    Raises `NonPositiveFisher` if the Cholesky factorization fails. Nothing is
    regularized: a matrix that cannot be factorized has no covariance."""
    F_matrix = np.asarray(F_matrix, dtype=np.float64)
    F_matrix = 0.5 * (F_matrix + F_matrix.T)
    keep_idx = [all_names.index(p) for p in keep_names]

    E = np.zeros((F_matrix.shape[0], len(keep_idx)))
    for j, idx in enumerate(keep_idx):
        E[idx, j] = 1.0

    try:
        c, low = cho_factor(F_matrix, check_finite=False)
    except np.linalg.LinAlgError as err:
        raise NonPositiveFisher(
            "Fisher matrix is not positive definite "
            f"({_eig_summary(np.linalg.eigvalsh(F_matrix))})") from err
    cov_subset = cho_solve((c, low), E, check_finite=False)
    cov_keep = cov_subset[np.ix_(keep_idx, range(len(keep_idx)))]

    return 0.5 * (cov_keep + cov_keep.T)
