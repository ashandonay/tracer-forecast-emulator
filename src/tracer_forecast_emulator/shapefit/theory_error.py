"""Theoretical-error covariance for the ShapeFit forecast (S119).

WHY THIS EXISTS
---------------
DESI add their systematic budget to the DATA COVARIANCE rather than inflating
parameter errors (S114, 2411.12021 §4): `C_total = C_stat + C_syst`, where
C_syst bundles window-rotation marginalisation, HOD+PWE modelling error, and
imaging systematics. There is therefore no stat-only full-shape product to
difference (S97), and our forecast has no systematic layer at all.

S114 proposed one: sigma(DESI syst cov)/sigma(DESI plain cov) through our
Fisher, ~1.28. Nothing there is tuned to DESI's answer, so it satisfies
`feedback_no_fudge_factors` -- but it is a FIXED per-tracer number measured at
DR1's cosmology and DR1's densities, and the emulator's whole job is to
interpolate over a box that varies both. It cannot transfer, and it would be
most wrong exactly at the box edges where nothing can check it.

This module builds the part that IS derivable, with no DESI product involved:
the error from truncating the perturbation theory at one loop. It follows the
theoretical-error formalism of Baldauf, Mirbabayi, Simonovic & Zaldarriaga
(2016, arXiv:1602.00674), used since throughout the EFT full-shape literature.

THE CONSTRUCTION
----------------
    E_ell(k)          = |P_ell(k)| * (k / k_NL)**p
    C_th[(l,k),(l',k')] = E_l(k) * E_l'(k') * exp(-(k - k')**2 / (2 * dk_corr**2))

Three pieces, each fixed by theory rather than by a fit:

  k_NL   the nonlinear scale, from the standard integral of the LINEAR power
         at this redshift. It is COMPUTED FROM THE COSMOLOGY, which is what
         makes this transfer across the design box where S114's 1.28 cannot.

  p      the power-counting exponent. Each loop costs (k/k_NL)**2 in standard
         EFT counting, so a one-loop model (REPT is one-loop LPT) has a leading
         two-loop error with p = 4. NOTE: published work uses effective
         exponents in roughly 2-4, because the counting assumes a power-law
         universe and the true n_eff is not -3. `p` is exposed for that reason
         and for sensitivity tests -- it is NOT a knob to close a gap. See the
         warning at the bottom of this docstring.

  dk_corr the coherence length of the error in k. Theory error is SMOOTH in k,
         not white -- a missing two-loop term tilts a broad range of scales
         together. 0.05 h/Mpc is the literature default and spans ~10 of our
         0.005-wide bins.

The Gaussian kernel across multipoles is deliberate: the same missing operators
feed ell=0 and ell=2, so their errors are correlated, and treating them as
independent would understate the term.

WHAT S112 PREDICTS WILL HAPPEN
------------------------------
S112 added our SSC to the windowed Gaussian and measured the data covariance
move 38% while the target sigmas moved 0.2%. The reason was structural:
`C_SSC = sigma_b^2 R R^T` is RANK ONE and broadband, and sn0p/alpha0p/alpha2p
are themselves smooth broadband shapes that the Schur marginalisation is
already removing -- so the marginalisation absorbed it.

C_th is low-rank and smooth too, so the same fate is a live possibility and the
honest thing is to measure it rather than assume otherwise. Two differences
argue it may survive where SSC did not: the (k/k_NL)**p envelope is steeply
rising rather than broadband, so it is not in the span of a constant (sn0p) or
a k^2 (alpha0p, alpha2p); and dk_corr gives it an effective rank of roughly
(kmax - kmin)/dk_corr per multipole rather than one. `theory_error_report()`
runs S112's exact diagnostic so the answer is measured either way -- and a null
result is a real result, not a failure.

WINDOWING
---------
S111 caught our SSC being an unwindowed construction paired with a windowed
Gaussian, which is a genuine inconsistency. It matters less here: C_th's own
coherence length (0.05, ~10 bins) is far broader than the survey window's
(nearest-neighbour correlation ~0.55, i.e. 1-2 bins), so convolving C_th would
barely change its structure. Built on the fit grid, consistent with how the
derivatives are computed on the unwindowed theory (S19 found the window nearly
a no-op for the compressed parameters).

DISCIPLINE
----------
`feedback_no_fudge_factors` is satisfied only while k_NL, p and dk_corr are set
from their definitions and then LEFT ALONE. The moment any of them is nudged
because the residual against DESI did not close, this becomes alpha_SN with
better manners. The test to keep applying: would you have written down the same
number if DESI had published something different? For k_NL from the cosmology,
yes. Whatever this produces, it gets reported.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = ["k_nonlinear", "envelope", "envelope_ratio",
           "theory_error_cov", "_A_REF", "_K_REF", "_Z_REF", "_KNL_REF"]

# Literature inputs. None of these is a fit parameter -- see the docstring.
_DK_CORR = 0.05          # coherence length of the error in k, h/Mpc
_LOOP_ORDER = 1          # REPT / velocileptors LPT is one-loop
_P_FROM_ORDER = lambda n: 2.0 * (n + 1)     # each loop costs (k/k_NL)^2

# THE ONE EXTERNALLY-ANCHORED NUMBER (S119).
#
# Chen, Vlah, Castorina & White (2021, arXiv:2012.04636) validate this model
# against two independent N-body suites and report accuracy "at the percent
# level for quasi-linear scales"; the companion velocileptors paper (Chen, Vlah
# & White 2020, arXiv:2005.00523) reports "sub-percent level on perturbative
# scales". We take A = 1% fractional error on P at the reference point.
#
# This is a property of the MODEL WE RUN, established against simulations, and
# would be identical had DESI published different sigmas. It is anchored at the
# POWER SPECTRUM level rather than by matching a parameter-level inflation, so
# it does not run through our own Fisher and carries no circularity.
_A_REF = 0.01
_K_REF = 0.2             # h/Mpc -- the fit kmax, where the accuracy is quoted
_Z_REF = 0.5             # representative validation redshift

# k_NL at (_Z_REF, DESI fiducial), computed once with k_nonlinear() so the
# reference ratio is a fixed constant rather than a second cosmology build per
# design point. Reproduce with:
#     te.k_nonlinear(bao_core._linear_pk_1d(fo, z=0.5))   at ctd.FID_SAMPLE
# For scale: the DR1 tracers run k_NL = 0.2002 (BGS, z=0.295) to 0.3438 (QSO,
# z=1.491), so with p=4 the envelope at fixed k spans 1.53x the reference for
# BGS down to 0.18x for QSO -- higher redshift is more linear, so the model is
# better there. That variation is the whole point: it is what a fixed
# per-tracer inflation factor cannot reproduce.
_KNL_REF = 0.22261


def envelope_ratio(k, k_nl, k_nl_ref, p):
    """[(k/k_NL) / (k_ref/k_NL_ref)]**p -- the dimensionless expansion parameter
    relative to the point where the model's accuracy was measured.

    Writing it as a RATIO is what makes the absolute k_NL convention drop out.
    An earlier draft used (k/k_NL)**p directly with k_NL from the displacement
    dispersion, which put E/P at 99% at k=0.2 -- a hundred times the measured
    accuracy -- because that k_NL convention does not pair with p=4. Only the
    COSMOLOGY DEPENDENCE of k_NL survives here, which is the part we want: a
    higher-redshift tracer has a larger k_NL, so at fixed k it sits earlier in
    the expansion and the error is smaller."""
    return ((np.asarray(k) / float(k_nl)) /
            (_K_REF / float(k_nl_ref))) ** float(p)


def k_nonlinear(pk_lin, kmin: float = 1e-4, kmax: float = 10.0,
                nk: int = 4096) -> float:
    r"""Nonlinear scale from the linear power at this redshift.

        k_NL^{-2} = (1 / 6 pi^2) \int dk P_lin(k)

    This is the standard definition (Baldauf+16 §2). It is the piece that makes
    the systematic layer cosmology-dependent: P_lin varies across the design
    box, so k_NL and hence the envelope vary with it -- which a fixed per-tracer
    inflation factor cannot do.

    `pk_lin` is a callable k -> P_lin(k), e.g. bao_core._linear_pk_1d(fo, z=z).
    """
    k = np.geomspace(float(kmin), float(kmax), int(nk))
    p = np.asarray(pk_lin(k), dtype=np.float64)
    integral = np.trapz(p, k) / (6.0 * np.pi ** 2)
    if not np.isfinite(integral) or integral <= 0.0:
        raise ValueError(f"non-finite or non-positive k_NL integral: {integral}")
    return float(integral ** -0.5)


def envelope(k: np.ndarray, pk_multipoles: np.ndarray, k_nl: float,
             k_nl_ref: float, p: Optional[float] = None,
             loop_order: int = _LOOP_ORDER, amplitude: float = _A_REF
             ) -> np.ndarray:
    """E_ell(k) = A * |P_ell(k)| * [(k/k_NL)/(k_ref/k_NL_ref)]**p.

    Shape (n_ells, nk). Absolute value because the quadrupole changes sign and
    the envelope is an error MAGNITUDE; the correlation structure lives
    entirely in the kernel.
    """
    if p is None:
        p = _P_FROM_ORDER(loop_order)
    k = np.asarray(k, dtype=np.float64)
    P = np.atleast_2d(np.asarray(pk_multipoles, dtype=np.float64))
    if P.shape[1] != k.size:
        raise ValueError(f"pk_multipoles has {P.shape[1]} k-bins, k has {k.size}")
    return float(amplitude) * np.abs(P) * envelope_ratio(k, k_nl, k_nl_ref, p)


def theory_error_cov(k: np.ndarray, pk_multipoles: np.ndarray, k_nl: float,
                     k_nl_ref: float, dk_corr: float = _DK_CORR,
                     p: Optional[float] = None,
                     loop_order: int = _LOOP_ORDER, amplitude: float = _A_REF,
                     correlate_ells: bool = True) -> np.ndarray:
    """Theoretical-error covariance on the flattened (ell, k) data vector.

    Returns (n_ells*nk, n_ells*nk), ordered ell-major to match `flattheory`.

    `correlate_ells=False` treats the multipoles' errors as independent, which
    is the less physical choice (the same missing operators feed both) and is
    here only as a sensitivity handle.
    """
    k = np.asarray(k, dtype=np.float64)
    E = envelope(k, pk_multipoles, k_nl, k_nl_ref, p=p,
                 loop_order=loop_order, amplitude=amplitude)
    n_ells, nk = E.shape

    dk = k[:, None] - k[None, :]
    rho = np.exp(-0.5 * (dk / float(dk_corr)) ** 2)          # (nk, nk)

    Eflat = E.reshape(-1)
    C = np.outer(Eflat, Eflat) * np.tile(rho, (n_ells, n_ells))
    if not correlate_ells:
        block = np.zeros((n_ells, n_ells))
        np.fill_diagonal(block, 1.0)
        C *= np.kron(block, np.ones((nk, nk)))

    C = 0.5 * (C + C.T)
    if not np.all(np.isfinite(C)):
        raise ValueError("non-finite theory-error covariance")
    return C
