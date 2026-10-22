"""Config-space (ξ) BAO pipeline — the direct analog of core.py's Fourier
machinery, consolidated into one module so the two frames can be read side by side.

Frame map (config here  ↔  Fourier in core):

    load_bundle / bb_basis            ↔  observable + BB setup inside build_bao_likelihood
    build_native_theory_*             ↔  the P-space theory in build_bao_likelihood
    gaussian_xi_multipole_cov         ↔  the FKP Gaussian cov (cov_engine="desilike")
      + gaussxi_cov_on_bundle_grid       (Grieb 2016 double-Bessel; config-native)
    bundle_fisher_sigmas              ↔  run_fisher / get_bao_fisher_covariance
    make_log_prob                     ↔  mcmc.py --space fourier (Fourier MCMC);
                                          driven for config space by mcmc.py --space config

Space-agnostic DESI / Fourier *reference* σ (bao-recon, desi_data.csv, production
Fisher) live in desi_reference.py — they are what BOTH frames are compared against.

What this module shares with core: ONLY the cosmology mapping
(`_to_bao_cosmo_params`), the fiducial template, and the fiducial nuisance values
returned by `build_bao_likelihood`. It never uses core's Fourier covariance,
theory, FKP/V_eff machinery, or SSC — the covariance comes from the DESI bundle or
the Grieb config-cov here.

A single fiducial cosmology is used across all three paths (Fisher, Grieb-cov, MCMC):
    _FID = {Om: 0.3152, h·r_d: 99.08}
The original scattered scripts had drifted to two slightly different fids (the MCMC
builder sat at h·r_d 99.53, ~0.45% off); they are now reconciled onto _FID.
"""
from __future__ import annotations
import os, sys, json, warnings
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path
from typing import Dict, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from tracer_forecast_emulator.bao import core
from tracer_forecast_emulator.fisher_guard import NonPositiveFisher, require_positive_definite  # noqa: F401
from util import TRACER_CONFIGS, effective_redshift, get_tracer_config
from desilike.theories.galaxy_clustering import (
    DampedBAOWigglesTracerCorrelationFunctionMultipoles,
    DampedBAOWigglesTracerPowerSpectrumMultipoles,
)
from tracer_forecast_emulator.bao.fkp_analytic_cov import (NZSlices, _fkp_integrals, P_FKP_DEFAULT,
                              fkp_p0_for, load_nz_slices)
from util import tracer_area as _tracer_area

# ---------------------------------------------------------------------------
# Fixed analysis settings
# ---------------------------------------------------------------------------
_FID = core.FID_COSMOLOGY   # ONE definition (core); guarded below
core.assert_desi_fiducial()  # DESI's alphas are relative to THEIR fiducial
# NO MODULE-LEVEL AREA. Every call site here has the tracer in hand and uses
# `_tracer_area(tracer)` (DESI 2024 II Table 2: BGS 7473, LRG 5740, ELG 5924,
# QSO 7249). A uniform 7500 lived here until 2026-08-25: S55 (e77905b) moved the
# n(z)/covariance geometry onto `_tracer_area` but left the three
# `build_bao_likelihood` calls on the uniform value, so one sigma evaluation
# carried per-tracer volumes in its covariance and 7500 in the nuisance
# fiducials setting Sigma_nl and sigma_s -- worth +0.02% (BGS) to +3.5%
# (ELG2 DM). That seam is closed and the constant is gone, so it cannot be
# reintroduced by reflex.


def _pivot(tracer: str) -> float:
    """DESI's FKP pivot for a tracer, measured from `*_desi_nx.csv` (S97).

    `P_FKP_DEFAULT = 1e4` is LRG's value and was being applied to every tracer,
    where Eq. (8.4) wants 7000 (BGS), 4000 (ELG) and 6000 (QSO). See shapefit
    CHANGELOG S55. Single-parent bins recover those values; the combined bin
    is measured rather than transcribed from yaml.

    Delegates to `fkp_analytic_cov.fkp_p0_for` so there is ONE definition of
    the pivot lookup -- S62c added the same helper for the Fourier path, and
    two copies of a lookup like this is precisely the seam that S54 left open
    for eight sections."""
    return fkp_p0_for(tracer)
# DESI 2024 III Table 5 (both P(k) and xi): Sigma_perp ~ N(fid, 1.0),
# Sigma_par ~ N(fid, 2.0), Sigma_s ~ N(., 2.0). desi-y1-kp's post-recon fit setup
# (desi_y1_cosmo_bindings/bindings_fs_bao.py) carries the same widths. Sigma_perp
# was 2.0 here until bao/§125; the data constrain it, so sigma moved <=0.1%.
# The prior CENTRES are ours (HOD + recon physics), not DESI's mock-fit Table 6.
_DESI_PRIOR_SCALE = {"sigmapar": 2.0, "sigmaper": 1.0, "sigmas": 2.0}
# DESI 2024 III Table 5 flat priors, used by the fixed-template analysis (bao/§127):
# the fit's bounds on b1 and dβ, and the box on the BAO dilations that the quoted
# posterior is truncated to.
_DESI_FLAT_BOUNDS = {"b1": (0.2, 4.0), "dbeta": (0.7, 1.3)}
_DESI_ALPHA_BOX = (0.8, 1.2)   # α_iso and α_AP

_DR1_DIR = Path.home() / "data" / "desi" / "bao_dr1"
_LIK_DIR = _DR1_DIR / "likelihoods"
_NAME_MAP = {"LRG3_ELG1": "LRG3+ELG1"}

# Wide k-grid for the config-cov double-Bessel transform [h/Mpc].
# kmax MUST be high enough to localize the shot-noise (white) floor onto the
# diagonal: in config space ∫dk k² jₗ(ks_i)jₗ(ks_j) → (π/2)δ(s_i-s_j)/s_i² only
# as kmax→∞; the delta has width ~π/kmax in s. At kmax=0.6 (π/kmax≈5 Mpc/h ≳ the
# ~4 Mpc/h bin width) the shot term smears off-diagonal → the cov is over-smooth
# and NUMERICALLY near-singular (cond ~1e10), which makes the Fisher inverse
# amplify a spurious near-null mode and underestimate σ by ~2× (and breaks MCMC).
# kmax≥1.0 restores cond ~1e3 (≈ the DESI bundle) and σ to the expected band;
# kmax=2.0 is converged with margin. Nk: σ and cond are identical from Nk=400
# (dk=5e-3) up to 10000 — the integrand only needs dk≲π/(2·s_max); Nk=2000
# (dk=1e-3) is safe even on the fine theory s-grid and ~5× cheaper than Nk=1e4,
# which matters for the cosmology-varying emulator cov build.
K_WIDE = np.linspace(1e-4, 2.0, 2000)

# DESI correlation-recon-poles bundles: (filename, z_eff).
_BUNDLES = {
    "BGS":       ("likelihood_correlation-recon-poles_BGS_BRIGHT-21.5_GCcomb_z0.1-0.4.h5", 0.295),
    "LRG1":      ("likelihood_correlation-recon-poles_LRG_GCcomb_z0.4-0.6.h5", 0.51),
    "LRG2":      ("likelihood_correlation-recon-poles_LRG_GCcomb_z0.6-0.8.h5", 0.706),
    "LRG3_ELG1": ("likelihood_correlation-recon-poles_LRG+ELG_LOPnotqso_GCcomb_z0.8-1.1.h5", 0.93),
    "ELG2":      ("likelihood_correlation-recon-poles_ELG_LOPnotqso_GCcomb_z1.1-1.6.h5", 1.317),
    "QSO":       ("likelihood_correlation-recon-poles_QSO_GCcomb_z0.8-2.1.h5", 1.491),
}


# ===========================================================================
# §1  Bundle I/O + broadband basis  (↔ observable/BB setup in build_bao_likelihood)
# ===========================================================================
def _assert_bundle_zeff(tracer, z_bundle):
    """The yaml z_eff must equal the bundle's.

    SUPERSEDED rationale (bao/§124, 2026-09-15): this docstring used to say
    config space PINS z_eff from tracers.yaml on purpose, because the bundle's
    window and covariance belong to DESI's z_eff. It no longer pins anywhere:
    the label generator (`XiSigmaGenerator.sigma_triplet`, since shapefit/§159),
    the MCMC builder and `bundle_fisher_sigmas` all derive z_eff through
    `util.effective_redshift` at the sample's N. At DR1's N that reproduces
    DESI's value to <=0.12%, so the window is still evaluated at essentially the
    redshift it was measured at. The yaml value is still what DESI published,
    and this check still keeps it matched to the bundle release.

    The two silently disagreed until 2026-07-31: the yaml carried DESI's DR2
    values (LRG3+ELG1 0.934, ELG2 1.321, QSO 1.484) against DR1 bundles
    (0.930, 1.317, 1.491). Small, but exactly the kind of drift that is
    invisible until it is expensive, so it is now an assertion.
    """
    # config space is DR1-only by construction (see the module header).
    z_cfg = float(get_tracer_config(tracer, data_release="dr1")["z_eff"])
    if abs(z_cfg - float(z_bundle)) > 1e-3:
        raise ValueError(
            f"z_eff mismatch for {tracer}: tracers.yaml has {z_cfg}, the DESI "
            f"bundle was measured at {z_bundle}. Config space pins the yaml "
            f"value, so these must agree — update tracers.yaml to the bundle's "
            f"release, or point _BUNDLES at the matching release.")


def _require_dr1(data_release, where):
    """Config space is DR1-only by construction: the DESI correlation bundles it
    reads (W, s-grids) and `_get_ntracers` (desi_data.csv's `passed`) are DR1's.
    It used to accept any `data_release` and quietly compute DR1; now it says so."""
    if str(data_release).lower() != "dr1":
        raise NotImplementedError(
            f"{where}: config space supports data_release='dr1' only (DESI DR1 "
            f"correlation bundles); got {data_release!r}. Use --space fourier for "
            f"other releases.")


def load_bundle(tracer):
    """Load a DESI correlation-recon-poles bundle: cov, the matrix W the file
    stores under "window" (a theory-to-observable REBINNING operator, rows sum to
    1, no mode coupling -- bao §106), observable (ells/s/data) and theory
    (ells/s) grids."""
    fname, z = _BUNDLES[tracer]
    _assert_bundle_zeff(tracer, z)
    with h5py.File(_LIK_DIR / fname, "r") as f:
        cov = np.asarray(f["covariance/value"][...])
        W = np.asarray(f["window/value"][...])
        obs_ells, obs_s, obs_data = [], [], []
        for k in sorted(f["observable"].keys()):
            if k.isdigit():
                obs_ells.append(int(f[f"observable/{k}/meta/ell"][()]))
                obs_s.append(np.asarray(f[f"observable/{k}/s"][...]))
                obs_data.append(np.asarray(f[f"observable/{k}/value"][...]))
        th_ells, th_s = [], []
        for k in sorted(f["window/theory"].keys()):
            if k.isdigit():
                th_ells.append(int(f[f"window/theory/{k}/meta/ell"][()]))
                th_s.append(np.asarray(f[f"window/theory/{k}/s"][...]))
    return {"cov": cov, "W": W, "z": z,
            "obs_ells": obs_ells, "obs_s": obs_s, "obs_data": obs_data,
            "th_ells": th_ells, "th_s": th_s}


def bb_basis(obs_ells, obs_s, n_total, powers=(0, 2)):
    """Polynomial broadband design matrix: columns s^p per (ell, power).

    Default powers=(0,2) are the b_{ell,0}, b_{ell,2} large-scale-systematics
    terms of DESI 2024 III Sec 4.3.2 (desilike `pcs2`'s `bl{ell}_*`), up to a
    rescaling of each column that a Fisher matrix is blind to. They are only PART
    of DESI's configuration-space broadband: the Hankel-transformed spline terms
    a_{2,0}, a_{2,1} on the quadrupole come from `pcs2_spline_columns` (bao/§125)."""
    cols = []
    cur = 0
    for _, s in zip(obs_ells, obs_s):
        n = len(s)
        for p in powers:
            col = np.zeros(n_total)
            col[cur:cur + n] = s ** p
            cols.append(col)
        cur += n
    return np.array(cols).T


def pcs2_spline_columns(template, bundle, n_k=4096):
    """Design columns for DESI's Hankel-transformed spline broadband terms.

    DESI 2024 III Sec 4.3.2 / Table 5: the configuration-space fit keeps only the
    n = 0, 1 spline terms of Eq. (4.7) on the quadrupole (a_{2,0}, a_{2,1}; the
    others vanish on the fitted scales), plus the b_{ell,n} polynomial terms of
    `bb_basis`. That is desilike's `pcs2` broadband, which desi-y1-kp uses for
    every DR1 correlation-function BAO fit. DESI fixes the terms on multipoles it
    does not fit (y1_data_fits_tools.py), so a monopole-only fit gets none.

    desilike adds each term to P_2(k) as its piecewise-cubic-spline kernel
    W3(k/kp - n), kp = 2 pi / r_d(fiducial), times a constant amplitude, and
    Hankel-transforms to xi. A Fisher matrix is blind to a column's scale, so the
    column is W @ [xi_2(s) = -int dk k^2 j2(ks) W3(k/kp - n) / 2pi^2], evaluated
    here directly: building a desilike theory per sample for these two columns
    cost ~1.2 s of a ~2 s sample. Validated against desilike's own `pcs2`
    responses (bao/§125). Returns (n_data, n_terms); (n_data, 0) for monopole-only.
    """
    from scipy.special import spherical_jn
    from desilike.theories.galaxy_clustering.bao import _kernel_func

    obs = {int(l) for l in bundle["obs_ells"]}
    n_data = sum(len(s) for s in bundle["obs_s"])
    th_ells = [int(l) for l in bundle["th_ells"]]
    if 2 not in obs or 2 not in th_ells:
        return np.zeros((n_data, 0))
    kp = 2.0 * np.pi / float(template.fiducial.rs_drag)
    k = np.linspace(0.0, 3.0 * kp, n_k)          # W3(k/kp - n) vanishes beyond (n+2) kp, n <= 1
    offsets = np.cumsum([0] + [len(s) for s in bundle["th_s"]])
    i2 = th_ells.index(2)
    s = np.asarray(bundle["th_s"][i2], dtype=np.float64)
    j2 = spherical_jn(2, np.outer(s, k))
    cols = []
    for n in (0, 1):
        kern = _kernel_func(np.abs(k / kp - n), kernel="pcs")
        xi2 = -np.trapezoid(k ** 2 * kern * j2, k, axis=1) / (2.0 * np.pi ** 2)
        full = np.zeros(offsets[-1])
        full[offsets[i2]:offsets[i2 + 1]] = xi2
        cols.append(bundle["W"] @ full)
    return np.stack(cols, axis=1)


def _get_ntracers(tracer):
    """Delegates to util.ntracers (S80) -- see the note in bao/mcmc.py."""
    from util import ntracers
    return ntracers(tracer, "dr1")


def _nz_slices_nx(tracer, cosmo, area_deg2, N_design, *, data_release):
    """NZSlices whose n-bar is DESI's NX (`nbar_total`), not N*frac/V (S90).

    `load_nz_slices` supplies the GEOMETRY -- z_mid and V_shell recomputed at
    this cosmology and area -- and `core.cov_nbar_per_slice` supplies the
    DENSITY, so the config-space covariance uses the same n-bar as z_eff and the
    Fourier path.

    Until S90 this module built n-bar = N*frac/V independently. That was the
    third density for one sample (core.py's note at the z_eff block names all
    three), and removing it was the whole point of S85/S87 -- but the wiring
    stopped at the Fourier path, so the emulator's own sigma-driver kept the old
    one. The two `load_nz_slices` frac/V filters are identical to
    `core._load_nz_slice_fractions` (slice_fraction > 0, renormalised, same file
    and order), which is what lets the arrays be combined element-wise; the
    shape check below is the guard if that ever drifts apart.

    Returns (NZSlices, source) -- the source string is propagated rather than
    swallowed because a silent fallback here is the S58 failure mode.
    """
    sl = load_nz_slices(tracer_bin=tracer, cosmo=cosmo, area_deg2=area_deg2,
                        N_design=N_design, data_release=data_release)
    _, _, frac, _ = core._load_nz_slice_fractions(tracer, data_release=data_release)
    if frac.shape != np.asarray(sl.nbar).shape:
        raise ValueError(
            f"{tracer}: slice-fraction shape {frac.shape} != geometry "
            f"{np.asarray(sl.nbar).shape}; the two n(z) readers have diverged")
    nbar, src = core.cov_nbar_per_slice(tracer, frac, sl.V, N_design,
                                        data_release=data_release)
    if not str(src).startswith("NX"):
        # Deliberately stderr, not warnings.warn: this module calls
        # warnings.filterwarnings("ignore") at import, which would swallow the
        # one message that must never be swallowed.
        print(f"WARNING {tracer}: config-space covariance fell back to '{src}' "
              "instead of DESI NX -- the sigma this produces is NOT the "
              "S85/S87 density", file=sys.stderr, flush=True)
    return NZSlices(z_mid=sl.z_mid, nbar=np.asarray(nbar, dtype=np.float64),
                    V=sl.V), str(src)


# ===========================================================================
# §2  Config-space Gaussian covariance (Grieb 2016, double-Bessel)
#     ↔ the FKP P-space Gaussian cov in core (cov_engine="desilike")
# ===========================================================================
def _cross_ell_sign(la: int, lb: int) -> float:
    """Real value of i^{la-lb} for even multipoles."""
    d = abs(la - lb) % 4
    if d == 0:
        return 1.0
    if d == 2:
        return -1.0
    raise ValueError(f"i^(l-l') not real for la={la}, lb={lb} (odd multipoles)")


def per_mode_sigma2(
    k: np.ndarray,
    P_ells_in: np.ndarray,
    ells_in: Sequence[int],
    ells_obs: Sequence[int],
    slices: NZSlices,
    P_FKP: float = P_FKP_DEFAULT,
    n_mu: int = 64,
    return_channels: bool = False,
    tracer_bin: str | None = None,
    n_factor: float = 1.0,
):
    """Per-mode multipole variance sigma^2_{l,l'}(k) (Grieb Eq. 19).

    Identical angular/FKP structure to fkp_analytic_cov.fkp_analytic_cov, but
    WITHOUT the k-shell bin_factor (that is supplied by the Bessel transform
    in gaussian_xi_multipole_cov). Returns a dict of (la, lb) -> (Nk,) arrays.

    If ``return_channels`` is True, returns the three physical channels
    ``(sv, cross, shot)`` — sample-variance (∝P²), cross (∝P) and pure-shot
    (∝P⁰) — as separate (la, lb) dicts instead of their sum. Used by the α_SN
    analysis (alpha_sn_check.py), which rescales only the shot channel.
    """
    k = np.asarray(k, dtype=np.float64)
    P_ells_in = np.asarray(P_ells_in, dtype=np.float64)
    Nk = k.size

    # `tracer_bin` sources the moments from the randoms instead of the slice
    # sum (S121). The slice sum evaluates sum_i V_i n_i^a w_i^b with n_i a
    # per-slice MEAN, where the integrals want int dV n^a; since <n>^a != <n^a>
    # that biases every moment low, in proportion to how patchy the selection
    # function is -- 1-3% for five tracers, 29% on ELG2's I22, whose fibre
    # priority is lowest. Worth +1.5% on sigma for BGS and +13-14% for ELG2.
    # `n_factor` keeps the N_tracers dependence: w_fkp is recomputed at the
    # design density, never frozen.
    I22, I44, I34, I24 = _fkp_integrals(
        slices, P_FKP=P_FKP, tracer_bin=tracer_bin, n_factor=n_factor)

    mu, mu_w = leggauss(n_mu)  # nodes in [-1,1], weights sum to 2
    L = {}
    for ell in set(list(ells_in) + list(ells_obs) + [0]):
        coeff = np.zeros(ell + 1)
        coeff[ell] = 1.0
        L[ell] = np.polynomial.legendre.legval(mu, coeff)

    # P(k, mu) on the quadrature grid, shape (n_mu, Nk).
    P_kmu = np.zeros((n_mu, Nk), dtype=np.float64)
    for i_ell, ell in enumerate(ells_in):
        P_kmu += L[ell][:, None] * P_ells_in[i_ell][None, :]

    sigma2: Dict[Tuple[int, int], np.ndarray] = {}
    sv: Dict[Tuple[int, int], np.ndarray] = {}
    cross: Dict[Tuple[int, int], np.ndarray] = {}
    shot: Dict[Tuple[int, int], np.ndarray] = {}
    for la in ells_obs:
        for lb in ells_obs:
            LaLb = L[la] * L[lb]
            mean_LLP2 = 0.5 * np.sum((LaLb * mu_w)[:, None] * P_kmu ** 2, axis=0)
            mean_LLP = 0.5 * np.sum((LaLb * mu_w)[:, None] * P_kmu, axis=0)
            mean_LL = 0.5 * float(np.sum(LaLb * mu_w))
            pre = (2 * la + 1) * (2 * lb + 1) * 2.0 / I22 ** 2
            sv[(la, lb)] = pre * mean_LLP2 * I44       # sample variance (∝ P²)
            cross[(la, lb)] = pre * 2.0 * mean_LLP * I34   # cross (∝ P)
            shot[(la, lb)] = pre * mean_LL * I24       # pure shot (∝ P⁰)
            sigma2[(la, lb)] = sv[(la, lb)] + cross[(la, lb)] + shot[(la, lb)]
    if return_channels:
        return sv, cross, shot
    return sigma2


def _binavg_spherical_jn(ell, k, s_centers, ds, n_sub=16):
    """Volume(s^2)-weighted bin-average of j_l(k s) over each s-bin.

        jbar_l(k; bin_i) = INT_{s_lo}^{s_hi} j_l(ks) s^2 ds / INT s^2 ds

    This matches how the binned xi estimator averages pairs over the bin,
    regularizing the otherwise cutoff-divergent shot-noise transform. Returns
    shape (Ns, Nk). If ds is None, falls back to point evaluation j_l(k s_i).
    """
    from scipy.special import spherical_jn
    k = np.asarray(k, dtype=np.float64)
    s_centers = np.asarray(s_centers, dtype=np.float64)
    if ds is None:
        return spherical_jn(ell, k[None, :] * s_centers[:, None])
    ds = np.broadcast_to(np.asarray(ds, dtype=np.float64), s_centers.shape)
    out = np.empty((s_centers.size, k.size), dtype=np.float64)
    for i, (sc, d) in enumerate(zip(s_centers, ds)):
        s_lo, s_hi = sc - 0.5 * d, sc + 0.5 * d
        ss = np.linspace(s_lo, s_hi, n_sub)
        w = ss ** 2
        # (n_sub, Nk) -> volume-weighted average over the bin
        j = spherical_jn(ell, k[None, :] * ss[:, None])
        out[i] = np.trapz(w[:, None] * j, ss, axis=0) / np.trapz(w, ss)
    return out


def gaussian_xi_multipole_cov(
    s: np.ndarray,
    ells_obs: Sequence[int],
    k: np.ndarray,
    P_ells_in: np.ndarray,
    ells_in: Sequence[int],
    slices: NZSlices,
    P_FKP: float = P_FKP_DEFAULT,
    n_mu: int = 64,
    ds: float | np.ndarray | None = None,
    jbar_cache: Dict[int, np.ndarray] | None = None,
    tracer_bin: str | None = None,
    n_factor: float = 1.0,
) -> np.ndarray:
    """Full Gaussian xi-multipole covariance on the s-grid.

    Parameters
    ----------
    s          : (Ns,) separations [Mpc/h] of the xi data vector (bin centers).
    ells_obs   : multipoles of the xi data vector, e.g. (0, 2) or (0,).
    k          : (Nk,) k-grid for the Bessel integral [h/Mpc]. Should span
                 well below the BAO scale to well above kmax of the signal;
                 uniform or quasi-uniform. dk is taken from diff(k).
    P_ells_in  : (N_in, Nk) model P_l(k), shot-noise-REMOVED (1/n added via
                 the I_NM structure). Multipoles listed in ells_in.
    ells_in    : multipoles present in P_ells_in, e.g. (0, 2, 4).
    slices     : NZSlices (cosmology/design-dependent n(z), V).
    ds         : s-bin width [Mpc/h] (scalar or per-bin). When given, the
                 Bessel functions are bin-volume-averaged over each s-bin —
                 the correct treatment of the binned xi estimator (regularizes
                 the shot-noise transform). If None, j_l is evaluated at bin
                 centers (point approximation; under-predicts shot noise).

    Returns
    -------
    (Nell*Ns, Nell*Ns) covariance, block-ordered by ells_obs (matching the
    desilike / bundle xi data-vector stacking: all s for l=0, then l=2, ...).
    """
    sigma2 = per_mode_sigma2(k, P_ells_in, ells_in, ells_obs, slices,
                             P_FKP=P_FKP, n_mu=n_mu,
                             tracer_bin=tracer_bin, n_factor=n_factor)
    return xi_cov_from_sigma2(s, ells_obs, k, sigma2, ds=ds, jbar_cache=jbar_cache)


def xi_cov_from_sigma2(
    s: np.ndarray,
    ells_obs: Sequence[int],
    k: np.ndarray,
    sigma2: Dict[Tuple[int, int], np.ndarray],
    ds: float | np.ndarray | None = None,
    jbar_cache: Dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    """Bessel double-transform a per-mode σ²_{ℓℓ'}(k) (from per_mode_sigma2) into
    the ξ-multipole covariance on the s-grid, block-ordered by ells_obs.

    Separating per_mode_sigma2 from this transform lets callers transform single
    channels (e.g. the α_SN shot-noise rescaling in alpha_sn_check.py) and
    recombine; gaussian_xi_multipole_cov is just per_mode_sigma2 + this.
    """
    s = np.asarray(s, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    Ns = s.size
    Nell = len(ells_obs)

    dk = np.empty_like(k)
    if k.size > 1:
        dk[1:-1] = 0.5 * (k[2:] - k[:-2])
        dk[0] = k[1] - k[0]
        dk[-1] = k[-1] - k[-2]
    else:
        dk[:] = 0.005

    # Bin-averaged (or point) spherical Bessel j_l(k s): (Ns, Nk) per ell. These
    # depend ONLY on (ell, k, s, ds) — fixed across cosmologies — so a sweep passes
    # a precomputed jbar_cache (build_jbar_cache) and skips this expensive step.
    if jbar_cache is None:
        j_cache = {ell: _binavg_spherical_jn(ell, k, s, ds) for ell in set(ells_obs)}
    else:
        j_cache = jbar_cache

    C = np.zeros((Nell * Ns, Nell * Ns), dtype=np.float64)
    inv2pi2 = 1.0 / (2.0 * np.pi ** 2)
    w_k = dk * k ** 2  # integration measure, shape (Nk,)

    for ia, la in enumerate(ells_obs):
        ja = j_cache[la]  # (Ns, Nk)
        for ib, lb in enumerate(ells_obs):
            jb = j_cache[lb]  # (Ns, Nk)
            sign = _cross_ell_sign(la, lb)
            integrand_w = (w_k * sigma2[(la, lb)])[None, :]  # (1, Nk)
            # C_block[i,j] = sign/(2pi^2) sum_a w_a k_a^2 sigma2_a ja[i,a] jb[j,a]
            block = sign * inv2pi2 * (ja * integrand_w) @ jb.T  # (Ns, Ns)
            C[ia * Ns:(ia + 1) * Ns, ib * Ns:(ib + 1) * Ns] = block

    # Symmetrize (kills tiny asymmetries from the la<->lb sign/measure).
    return 0.5 * (C + C.T)


def build_jbar_cache(ells, k, s, ds):
    """Precompute the bin-averaged spherical-Bessel matrices jₗ(k·s), (Ns,Nk)
    per ℓ, for a FIXED (s, k, ds). These are cosmology-independent — the only
    cosmology dependence of the Grieb cov is the per-mode σ²(k) — so for a
    multi-cosmology sweep this is built ONCE and passed to
    gaussian_xi_multipole_cov(..., jbar_cache=cache), collapsing the per-cosm
    cov to per_mode_sigma2 + a few BLAS matmuls."""
    return {ell: _binavg_spherical_jn(ell, k, s, ds) for ell in set(ells)}


def _wide_Pell(tracer, info):
    """Evaluate P_ℓ(k) (shot-noise free) on K_WIDE, ells (0,2,4), at fid.

    Reuses the fid template from `info` so the cosmology matches exactly.
    """
    cfg = get_tracer_config(tracer, data_release="dr1")
    template = info["template"]
    # broadband="power" not "pcs": the cov uses only the FIDUCIAL P_ℓ(k) (BB
    # nuisance = 0), where the two bases give byte-identical P. "power" avoids a
    # ~600 ms ONE-TIME-PER-PROCESS JAX compile of the "pcs" B-spline basis — a
    # real saving when the 10k sweep is sharded across many short-lived worker
    # processes (each compiles once). NB it does NOT remove the dominant
    # per-cosmology cost: desilike bakes the cosmology-dependent template P(k) as
    # jit constants, so each new cosmology forces a ~800 ms retrace regardless.
    theory = DampedBAOWigglesTracerPowerSpectrumMultipoles(
        template=template, mode="recsym", ells=(0, 2, 4),
        smoothing_radius=float(cfg["smoothing_scale"]),
        model="fog-damping", broadband="power",
    )
    # Drive the theory's k-grid directly to K_WIDE.
    theory.init.update(k=K_WIDE)
    theory(**{k: v for k, v in info["params"].items()
              if k in {p.name for p in theory.all_params}})
    P = np.asarray(theory.power, dtype=np.float64)  # (n_ells, Nk_wide)
    assert P.shape[0] == 3, f"expected 3 multipoles (0,2,4), got {P.shape}"
    return P  # ells_in order (0,2,4)


def gaussxi_cov_on_bundle_grid(tracer, info, bundle, cosmology=None):
    """Build the analytic Gaussian ξ-cov on the bundle observable s-grid.

    Returns (C_obsgrid, C_rebinned) where C_rebinned = W @ C_theory @ W^T is the
    theory-grid cov rebinned onto the observable grid (W rebins; bao §106).
    """
    cfg = get_tracer_config(tracer, data_release="dr1")
    # This used the MODULE-level _FID while its P(k) came from `info`, so a
    # caller building `info` at another cosmology silently got a covariance
    # whose n(z) slices and template disagreed. Pass the same cosmology to
    # both, or neither.
    theta, hrdrag = core._to_bao_cosmo_params(
        {**core.PARAM_DEFAULTS, **core.resolve_cosmology(cosmology)})
    cosmo = core.get_cosmo(("DESI", dict(theta)))
    slices, _ = _nz_slices_nx(
        tracer, cosmo, _tracer_area(tracer),
        # This module is DR1-only by construction: _get_ntracers reads
        # desi_data.csv's `passed`, which is DR1-only (S62c).
        float(_get_ntracers(tracer)), data_release="dr1",
    )

    P_wide = _wide_Pell(tracer, info)  # (3, Nk) for ells (0,2,4)

    # Bundle observable s-grid & ells (data-vector stacking order).
    obs_ells = list(bundle["obs_ells"])
    obs_s = bundle["obs_s"]
    # All obs_s entries should be the same grid; verify and use the first.
    s_grid = np.asarray(obs_s[0], dtype=np.float64)
    for arr in obs_s[1:]:
        if not np.allclose(arr, s_grid):
            raise ValueError("bundle obs_s differs per ell; need per-ell s-grid handling")
    ds_obs = float(np.mean(np.diff(s_grid)))

    C_obsgrid = gaussian_xi_multipole_cov(
        s=s_grid, ells_obs=tuple(obs_ells),
        k=K_WIDE, P_ells_in=P_wide, ells_in=(0, 2, 4),
        slices=slices, ds=ds_obs, P_FKP=_pivot(tracer), tracer_bin=tracer,
    )

    # Rebinned variant: build on the THEORY s-grid (th_s, th_ells), then map onto
    # the observable bins with the bundle's rebinning matrix W:
    # C_obs = W @ C_theory @ W^T. W carries no survey mode coupling (bao §106).
    th_ells = list(bundle["th_ells"])
    th_s = bundle["th_s"]
    s_th = np.asarray(th_s[0], dtype=np.float64)
    for arr in th_s[1:]:
        if not np.allclose(arr, s_th):
            raise ValueError("bundle th_s differs per ell")
    ds_th = float(np.mean(np.diff(s_th)))
    C_theory = gaussian_xi_multipole_cov(
        s=s_th, ells_obs=tuple(th_ells),
        k=K_WIDE, P_ells_in=P_wide, ells_in=(0, 2, 4),
        slices=slices, ds=ds_th, P_FKP=_pivot(tracer), tracer_bin=tracer,
    )
    W = bundle["W"]
    if W.shape[1] != C_theory.shape[0]:
        raise ValueError(f"W cols {W.shape[1]} != C_theory {C_theory.shape[0]}")
    C_rebinned = W @ C_theory @ W.T
    C_rebinned = 0.5 * (C_rebinned + C_rebinned.T)
    return C_obsgrid, C_rebinned


def _validate_shotnoise_limit(verbose: bool = True) -> bool:
    """With P_l(k)=0 (pure shot noise) and uniform n(z), sigma^2_{00}(k) is a
    k-independent constant C0 = 2 * I_24 / I_22^2, and

        C^xi_00(s_i, s_j) = C0/(2pi^2) * INT_0^kmax dk k^2 j_0(k s_i) j_0(k s_j).

    We check the implementation reproduces this analytic integrand sum exactly
    (it should, to ~1e-12, since it IS the same sum), validating the (2pi^2),
    dk, k^2 and i^{l-l'} normalization that silently broke the prior attempt.
    """
    # Uniform single-slice n(z): one shell, n=3e-4, V=1e9 (Mpc/h)^3.
    slices = NZSlices(z_mid=np.array([0.5]),
                      nbar=np.array([3.0e-4]),
                      V=np.array([1.0e9]))
    k = np.linspace(1e-4, 0.5, 4000)
    P0 = np.zeros_like(k)  # pure shot noise
    s = np.array([30.0, 50.0, 80.0, 120.0])

    C = gaussian_xi_multipole_cov(
        s, ells_obs=(0,), k=k, P_ells_in=P0[None, :], ells_in=(0,),
        slices=slices,
    )

    I22, I44, I34, I24 = _fkp_integrals(slices)
    C0 = 2.0 * I24 / I22 ** 2
    from scipy.special import spherical_jn
    dk = np.empty_like(k)
    dk[1:-1] = 0.5 * (k[2:] - k[:-2]); dk[0] = k[1]-k[0]; dk[-1] = k[-1]-k[-2]
    ref = np.zeros((s.size, s.size))
    for i in range(s.size):
        for j in range(s.size):
            ji = spherical_jn(0, k * s[i]); jj = spherical_jn(0, k * s[j])
            ref[i, j] = C0 / (2*np.pi**2) * np.sum(dk * k**2 * ji * jj)

    rel = np.max(np.abs(C - ref) / np.maximum(np.abs(ref), 1e-300))
    ok = rel < 1e-10
    if verbose:
        print(f"[shotnoise limit] C0={C0:.4e}  max_rel_diff={rel:.2e}  "
              f"{'PASS' if ok else 'FAIL'}")
        print(f"  diag C^xi_00(s,s): {np.diag(C)}")
        print(f"  positive-definite: {np.all(np.linalg.eigvalsh(C) > 0)}")
    return ok


# ===========================================================================
# §3  Native ξ-theory + Fisher  (↔ fourier_space.run_fisher / get_bao_fisher_covariance)
# ===========================================================================
def bundle_fisher_sigmas(tracer, cov_override=None, info=None, bundle=None,
                         data_release="dr1", cosmology=None, centre=None):
    """Return dict with σ(DH/rd), σ(DM/rd), σ(DV/rd) from native-ξ Fisher.

    cov_override: optional ndarray to substitute for bundle['cov']. Pass the
    Grieb analytic cov (the forecast default for the emulator generator) or a
    banded bundle cov (for the diagnostics that probe which off-diagonal
    structure drives σ_q). Must match bundle data-vector shape.
    info, bundle: optional prebuilt lean info / loaded bundle. The multi-cosmology
    generator builds these ONCE per cosmology (info) / ONCE total (bundle) and
    passes them in, so this function doesn't redundantly rebuild the template.
    centre: optional {param: value} the Fisher is evaluated at, overriding
    info's nuisance values and q = 1 -- the best fit of a fixed-template analysis
    (bao/§127). The returned D/rd conversion is still info's template's; callers
    passing a centre convert cov_q themselves.
    """
    _require_dr1(data_release, "bundle_fisher_sigmas")
    cfg = get_tracer_config(tracer, data_release="dr1")
    apmode = "qiso" if core.is_iso_tracer_bin(tracer, data_release) else "qparqper"
    if info is None:
        # lean=True: skip the desilike observable/Fourier-cov/likelihood build.
        # This path uses only the template + fiducial nuisance values; the ξ-cov
        # and native ξ-theory are built below. ~6.7× faster per cosmology.
        theta, hrdrag = core._to_bao_cosmo_params(
            {**core.PARAM_DEFAULTS, **core.resolve_cosmology(cosmology)})
        _n = _get_ntracers(tracer)
        info = core.build_bao_likelihood(
            N_tracers=_n, theta_cosmo=theta, hrdrag=hrdrag,
            tracer_bin=tracer, zrange=cfg["zrange"],
            z_eff=effective_redshift(tracer, n_tracers=_n, data_release="dr1"),
            area=_tracer_area(tracer), apmode=apmode, lean=True,
        )
    if "likelihood" in info:  # full build only; template self-initializes
        info["likelihood"](**info["params"])
    tmpl = info["template"]
    if bundle is None:
        bundle = load_bundle(tracer)
    smoothing = float(cfg["smoothing_scale"])

    # broadband="power": this Fisher zeroes the theory's internal broadband
    # (bb_zero below) and uses a SEPARATE analytic BB basis (bb_basis), so the
    # theory's BB shape is irrelevant and ξ at BB=0 is byte-identical (verified).
    # "power" avoids the ~700 ms one-time-per-process "pcs" JAX compile (helps
    # sharded parallel runs); the per-cosmology template retrace remains.
    native = DampedBAOWigglesTracerCorrelationFunctionMultipoles(
        s=bundle["th_s"][0], ells=tuple(bundle["th_ells"]),
        template=tmpl, mode="recsym", smoothing_radius=smoothing,
        model="fog-damping", broadband="power",
    )

    base = {}
    for k in ("b1", "sigmapar", "sigmaper", "sigmas"):
        if k in info["params"]:
            base[k] = float(info["params"][k])
    bb_zero = {p.name: 0.0 for p in native.all_params
               if (p.name.startswith("al") or p.name.startswith("bl"))}
    base.update(bb_zero)
    if centre:
        base.update({k: float(v) for k, v in centre.items()})
    native_pnames = {p.name for p in native.all_params}

    def predict(overrides=None):
        params = dict(base)
        if overrides:
            params.update(overrides)
        p_filt = {k: v for k, v in params.items() if k in native_pnames}
        native(**p_filt)
        xi = np.asarray(native.corr)
        xi_flat = np.concatenate([xi[i] for i in range(xi.shape[0])])
        return bundle["W"] @ xi_flat

    cov_src = bundle["cov"] if cov_override is None else cov_override
    cov = 0.5 * (cov_src + cov_src.T)
    # bao/§133: the Fisher below is a Fisher only if cov is positive definite.
    # inv() does not check; near omega_cdm = 0 the Grieb cov's condition number
    # passes 1/eps and roundoff leaves eigenvalues < 0. Refuse, don't regularize.
    require_positive_definite(cov, "config-space xi covariance")
    C_inv = np.linalg.inv(cov)

    # Parameter set: q's first, then nuisances. For qiso (sparse tracers,
    # ξ₀-only) drop dbeta — matches desilike's auto-fix when ells=(0,) and
    # DESI Adame+24's sparse-tracer analysis. RSD info isn't in ξ₀ data, so
    # keeping dbeta free injects a spurious correlation that biases the
    # Schur-marginalized qiso uncertainty.
    nl_params = (
        ("qiso", "b1", "sigmas", "sigmapar", "sigmaper")
        if apmode == "qiso"
        else ("qpar", "qper", "b1", "dbeta", "sigmas", "sigmapar", "sigmaper")
    )
    steps = {"qpar": 0.01, "qper": 0.01, "qiso": 0.01, "b1": 0.05,
             "dbeta": 0.05, "sigmas": 0.05, "sigmapar": 0.1, "sigmaper": 0.1}

    fid_vals = {}
    for p in nl_params:
        if p in base:
            fid_vals[p] = base[p]
        else:
            for q in native.all_params:
                if q.name == p:
                    fid_vals[p] = float(q.value); break
            else:
                fid_vals[p] = 1.0

    data = np.concatenate(bundle["obs_data"])
    n_data = data.size

    # 5-point central differences, O(h^4). The 2-point O(h^2) stencil used until
    # bao/§125 biased sigma HIGH by 0.28-0.52% at these steps (against a converged
    # 5-point reference; the error fell 4x per halving). The Fourier frame's
    # desilike Fisher is exact (autodiff), so this also removes a frame asymmetry.
    J = np.zeros((n_data, len(nl_params)), dtype=np.float64)
    for i, p in enumerate(nl_params):
        dp = steps[p]
        f = lambda d: predict({**fid_vals, p: fid_vals[p] + d})
        J[:, i] = (-f(2 * dp) + 8.0 * f(dp) - 8.0 * f(-dp) + f(-2 * dp)) / (12.0 * dp)

    # DESI's configuration-space broadband (pcs2): the b_{ell,0}, b_{ell,2}
    # polynomial terms per fitted multipole plus the a_{2,0}, a_{2,1} spline terms
    # on the quadrupole. Until bao/§125 only the polynomial half was here.
    BB = np.concatenate([
        bb_basis(bundle["obs_ells"], bundle["obs_s"], n_data, powers=(0, 2)),
        pcs2_spline_columns(tmpl, bundle),
    ], axis=1)
    J_full = np.concatenate([J, BB], axis=1)
    F = J_full.T @ C_inv @ J_full

    # DESI Σ priors (DESI 2024 III Table 5): Σ_⊥ ~ N(fid, 1), Σ_∥ ~ N(fid, 2),
    # σ_s ~ N(fid, 2), centred on our physics fiducials.
    for i, p in enumerate(nl_params):
        if p in _DESI_PRIOR_SCALE:
            F[i, i] += 1.0 / _DESI_PRIOR_SCALE[p] ** 2

    # Schur-marginalize down to q params.
    idx_keep = [0] if apmode == "qiso" else [0, 1]
    idx_marg = [i for i in range(F.shape[0]) if i not in idx_keep]
    F_kk = F[np.ix_(idx_keep, idx_keep)]
    F_km = F[np.ix_(idx_keep, idx_marg)]
    F_mm = F[np.ix_(idx_marg, idx_marg)]
    F_marg = F_kk - F_km @ np.linalg.solve(F_mm, F_km.T)
    cov_q = np.linalg.inv(F_marg)

    # Transform σ_q → σ(D/rd) using OUR template fid values.
    # S103: via core.fid_over_rd so the SAMPLED hrdrag actually sets r_d.
    DH, DM, DV = core.fid_over_rd(tmpl, info["rd"] * core._H_FID)

    if apmode == "qiso":
        sig_q = float(np.sqrt(cov_q[0, 0]))
        # In qiso mode, σ(DH/rd) and σ(DM/rd) are formally σ_qiso × (D/rd)_fid each
        # (with the AP degeneracy meaning these track 1:1 along iso direction).
        sig_DH = sig_q * DH; sig_DM = sig_q * DM; sig_DV = sig_q * DV
    else:
        # σ(DH/rd) = σ(qpar) · DH/rd; σ(DM/rd) = σ(qper) · DM/rd.
        # σ²(DV/rd) via AP transform from cov(qpar, qper).
        sig_qpar = float(np.sqrt(cov_q[0, 0]))
        sig_qper = float(np.sqrt(cov_q[1, 1]))
        sig_DH = sig_qpar * DH
        sig_DM = sig_qper * DM
        # σ²(ln DV) = (1/3)² var(qpar) + (2/3)² var(qper) + 2·(1/3)·(2/3)·cov(qpar, qper)
        var_lnDV = (cov_q[0, 0] / 9.0) + (4.0 * cov_q[1, 1] / 9.0) + (4.0 * cov_q[0, 1] / 9.0)
        sig_DV = float(np.sqrt(max(var_lnDV, 0.0))) * DV
        denom = max(sig_qpar * sig_qper, 1e-30)
        rho_DH_DM = float(np.clip(cov_q[0, 1] / denom, -core._RHO_CLIP, core._RHO_CLIP))
        cov_DH_DM = rho_DH_DM * sig_DH * sig_DM

    out = {"DH_over_rs": sig_DH, "DM_over_rs": sig_DM, "DV_over_rs": sig_DV,
            "DH_over_rd_fid": DH, "DM_over_rd_fid": DM, "DV_over_rd_fid": DV,
            "apmode": apmode, "cov_q": cov_q, "fisher_q": F_marg}
    if apmode == "qparqper":
        out["rho_DH_DM"] = rho_DH_DM
        out["cov_DH_DM"] = cov_DH_DM
    return out


# ===========================================================================
# §3.5  Multi-cosmology σ-triplet GENERATOR  (emulator sample driver)
# ===========================================================================
# Production driver for emulator training samples: θ → σ(DH/rd, DM/rd, DV/rd),
# with the analytic Grieb Gaussian cov as the forecast default (no DESI-data
# dependence). The DESI bundle cov is NOT usable here — it is a single fixed
# realization at one cosmology — so the generator is purely first-principles.
#
# Frame-fixed inputs — the rebinning matrix W, the s-grids, the spherical-Bessel
# basis, and the FKP moments' geometry (the randoms-derived NX table) — are fixed
# at DESI's fiducial frame and reused for every cosmology. Cosmology enters the
# cov ONLY through the template P_ℓ(k) (+ AP via the q parameters in the Fisher);
# N enters through the moments' n_factor. There is no survey window here (§106).
#
# Per-cosmology cost (profiled, LRG2): lean template build (~0.45 s) + Grieb cov
# (per_mode_sigma2 + cached-Bessel matmuls, ~0.1 s) + native-ξ Fisher Jacobian.
class XiSigmaGenerator:
    """Per-tracer σ-triplet generator. Construct once (precomputes the fixed
    survey geometry + Bessel basis), then call ``sigma_triplet(**cosmo)`` for
    each sampled cosmology. Thread the same instance across a cosmology sweep."""

    def __init__(self, tracer, data_release="dr1"):
        _require_dr1(data_release, "XiSigmaGenerator")
        self.tracer = tracer
        self.data_release = data_release
        self.cfg = get_tracer_config(tracer, data_release=data_release)
        self.apmode = "qiso" if core.is_iso_tracer_bin(tracer, data_release) else "qparqper"
        self.bundle = load_bundle(tracer)

        # DESI's fiducial frame (frame-fixed, not varied per cosmology; see the
        # §3.5 header note).
        theta_fid, hrdrag_fid = core._to_bao_cosmo_params(
            {**core.PARAM_DEFAULTS, **_FID})
        cosmo_fid = core.get_cosmo(("DESI", dict(theta_fid)))
        # Kept for the fixed analysis template (bao/§127): one instance, so its
        # CLASS run is paid once per process rather than once per sample.
        self._theta_fid, self._hrdrag_fid, self._cosmo_fid = theta_fid, hrdrag_fid, cosmo_fid
        self._N_fid = float(_get_ntracers(tracer))
        # No n(z) slices: the FKP moments come from the vendored randoms-derived
        # table at n_factor = N/N_DR1 (`_fkp_integrals`), which never read the
        # per-slice densities this used to build and rescale per sample.

        # Theory s-grid + rebinning matrix: the theory-grid cov, rebinned by W, is
        # what feeds the Fisher, so only that grid's Bessel basis is needed.
        th_s = self.bundle["th_s"]
        s_th = np.asarray(th_s[0], dtype=np.float64)
        for arr in th_s[1:]:
            if not np.allclose(arr, s_th):
                raise ValueError("bundle th_s differs per ell")
        self.s_th = s_th
        self.th_ells = list(self.bundle["th_ells"])
        self.ds_th = float(np.mean(np.diff(s_th)))
        self.W = self.bundle["W"]
        # Cosmology-independent Bessel basis on (s_th, K_WIDE, ds_th): built ONCE.
        self.jbar_cache = build_jbar_cache(self.th_ells, K_WIDE, s_th, self.ds_th)

    def grieb_cov(self, info, N_tracers=None, extra_params=None):
        """Grieb Gaussian ξ-covariance on the observable bins, C = W C_theory Wᵀ,
        via the cached Bessel basis. W only REBINS the theory s-grid onto the
        bundle's observable bins; there is no survey window in config space
        (bao §106). N_tracers sets the FKP moments' density. extra_params (e.g.
        q's) are applied on top of info's when evaluating P."""
        if extra_params:
            info = {**info, "params": {**info["params"], **extra_params}}
        P_wide = _wide_Pell(self.tracer, info)
        C_theory = gaussian_xi_multipole_cov(
            s=self.s_th, ells_obs=tuple(self.th_ells), k=K_WIDE,
            P_ells_in=P_wide, ells_in=(0, 2, 4), slices=None,
            ds=self.ds_th, jbar_cache=self.jbar_cache,
            P_FKP=_pivot(self.tracer),
            # S121: randoms-derived FKP moments. n_factor is the sampled density
            # relative to DR1, which is what keeps w_fkp -- and so the moments --
            # moving with N_tracers instead of frozen at the fiducial.
            tracer_bin=self.tracer,
            n_factor=(float(N_tracers) / self._N_fid
                      if N_tracers is not None else 1.0))
        C = self.W @ C_theory @ self.W.T
        return 0.5 * (C + C.T)

    def sigma_triplet(self, N_tracers=None, z_eff=None, fixed_template=False,
                      **cosmo_overrides):
        """(N_tracers, θ) → {DH_over_rs, DM_over_rs, DV_over_rs, ...}. Pass the
        tracer count and cosmology as keyword overrides on PARAM_DEFAULTS, e.g.
        ``sigma_triplet(N_tracers=1e6, Om=0.31, hrdrag=99.5)``; no args → the DR1
        fiducial. N_tracers feeds BOTH the nuisance fids (Σ_par/⊥, σ_s via n̄) and
        the covariance's FKP moments; the rebinning W and survey frame stay fixed.

        ``fixed_template=False`` (the label convention): the template sits at θ with
        q = 1. ``True`` (bao/§127) forecasts the measurement DESI's pipeline would
        make in universe θ -- DESI's fiducial template and frame fitted to θ's data
        vector, with Table 5's α box. The two agree to <=5e-4 at the fiducial and
        within a few percent near it; far from it the fixed-template analysis
        fails to fit or loses the BAO, which is why it is not the label default.

        ``z_eff=None`` derives it from the n(z) slices at this N_tracers in
        DESI's fiducial frame, the same function the Fourier path uses
        (shapefit/§159). It was pinned to tracers.yaml until then, which is
        DESI's DR1 value -- reproduced by the derivation to <=0.12% at DR1's
        density -- but froze it at that density across the whole N axis. W stays
        the bundle's and does not move with z_eff. Pass a float to pin."""
        N = float(N_tracers) if N_tracers is not None else self._N_fid
        sample = {**core.PARAM_DEFAULTS, **_FID, **cosmo_overrides}
        theta_cosmo, hrdrag = core._to_bao_cosmo_params(sample)
        if z_eff is None:
            z_eff = effective_redshift(self.tracer, n_tracers=N,
                                       data_release=self.data_release)
        build = dict(N_tracers=N, tracer_bin=self.tracer, zrange=self.cfg["zrange"],
                     z_eff=float(z_eff), area=_tracer_area(self.tracer),
                     apmode=self.apmode, lean=True)
        info = core.build_bao_likelihood(theta_cosmo=theta_cosmo, hrdrag=hrdrag, **build)
        if not fixed_template:
            cov = self.grieb_cov(info, N_tracers=N)
            return bundle_fisher_sigmas(self.tracer, cov_override=cov,
                                        info=info, bundle=self.bundle, data_release=self.data_release)
        info_fid = core.build_bao_likelihood(
            theta_cosmo=self._theta_fid, hrdrag=self._hrdrag_fid, cosmo=self._cosmo_fid, **build)
        return fixed_template_sigmas(self, info, info_fid, hrdrag, N)


def _native_xi_theory(tracer, bundle, template):
    """The native ξ theory `bundle_fisher_sigmas` builds, on `template`."""
    cfg = get_tracer_config(tracer, data_release="dr1")
    return DampedBAOWigglesTracerCorrelationFunctionMultipoles(
        s=bundle["th_s"][0], ells=tuple(bundle["th_ells"]), template=template,
        mode="recsym", smoothing_radius=float(cfg["smoothing_scale"]),
        model="fog-damping", broadband="power")


def _xi_predictor(native, bundle):
    names = {p.name for p in native.all_params}
    bb_zero = {p.name: 0.0 for p in native.all_params if p.name[:2] in ("al", "bl")}

    def predict(params):
        native(**{k: v for k, v in {**bb_zero, **params}.items() if k in names})
        xi = np.asarray(native.corr)
        return bundle["W"] @ np.concatenate([xi[i] for i in range(xi.shape[0])])
    return predict


def _template_frame(native, template, params):
    """Evaluate `native` at `params`, then read `template`'s fiducial-cosmology
    distances (Mpc/h and over CLASS's r_drag) and growth."""
    names = {p.name for p in native.all_params}
    native(**{k: v for k, v in params.items() if k in names})
    t = template
    return dict(DH=float(t.DH_fid), DM=float(t.DM_fid),
                DHr=float(t.DH_over_rd_fid), DMr=float(t.DM_over_rd_fid),
                DVr=float(t.DV_over_rd_fid),
                sigma8=float(t.sigma8_fid), fsigma8=float(t.fsigma8_fid))


def _q_params(apmode, qpar, qper):
    if apmode == "qiso":
        return {"qiso": qpar ** (1.0 / 3.0) * qper ** (2.0 / 3.0)}
    return {"qpar": qpar, "qper": qper}


def fit_fixed_template(tracer, apmode, bundle, template, data, cov, start, prior_centre):
    """Best fit of `template`'s native-ξ model to `data`: the nonlinear parameters
    of `bundle_fisher_sigmas`, the pcs2 broadband marginalised analytically (it is
    linear, so projecting it out is exact), DESI 2024 III Table 5 Gaussian priors on
    the Σs centred on `prior_centre` and its flat bounds on b1 and dβ. The α box is
    applied to the posterior instead (`alpha_box_posterior`). Returns (best-fit
    params, χ²_min)."""
    from scipy.optimize import least_squares
    nl = (["qiso", "b1", "sigmas", "sigmapar", "sigmaper"] if apmode == "qiso"
          else ["qpar", "qper", "b1", "dbeta", "sigmas", "sigmapar", "sigmaper"])
    predict = _xi_predictor(_native_xi_theory(tracer, bundle, template), bundle)
    BB = np.concatenate([
        bb_basis(bundle["obs_ells"], bundle["obs_s"], data.size, powers=(0, 2)),
        pcs2_spline_columns(template, bundle)], axis=1)
    L = np.linalg.cholesky(0.5 * (cov + cov.T))
    Q, _ = np.linalg.qr(np.linalg.solve(L, BB))
    white_data = np.linalg.solve(L, data)
    fixed = {k: v for k, v in start.items() if k not in nl}

    def residuals(x):
        p = {**fixed, **dict(zip(nl, x))}
        r = white_data - np.linalg.solve(L, predict(p))
        r = r - Q @ (Q.T @ r)
        prior = [(p[k] - prior_centre[k]) / _DESI_PRIOR_SCALE[k]
                 for k in nl if k in _DESI_PRIOR_SCALE]
        return np.concatenate([r, prior])

    lo = np.array([_DESI_FLAT_BOUNDS.get(k, (-np.inf, np.inf))[0] for k in nl])
    hi = np.array([_DESI_FLAT_BOUNDS.get(k, (-np.inf, np.inf))[1] for k in nl])
    x0 = np.clip(np.array([float(start.get(k, 1.0)) for k in nl]), lo, hi)
    sol = least_squares(residuals, x0, x_scale=np.maximum(np.abs(x0), 0.1),
                        bounds=(lo, hi), xtol=1e-10, ftol=1e-12)
    return {**fixed, **dict(zip(nl, sol.x))}, float(np.sum(sol.fun ** 2))


def alpha_box_posterior(apmode, centre, fisher_q, n_sigma=8.0, n_grid=801):
    """Mean and covariance of the q's that DESI's fit would quote: the Gaussian
    likelihood N(centre, fisher_q⁻¹) times Table 5's flat priors α_iso, α_AP ∈
    [0.8, 1.2] (α_iso only for 1D fits), flat in those coordinates as DESI samples
    them.

    1D: a normal truncated to the box, exactly. 2D: integrated on a grid flat in
    (α_iso, α_AP) over the box ∩ ±n_sigma of the likelihood (linearised into α
    coordinates), or the whole box when the Fisher has no information left. Where
    the BAO is detected this reproduces the Fisher to ~1e-3 (the prior's Jacobian
    between α and q coordinates); where it is not, the box's spread replaces a
    diverging σ.

    Returns (mean, cov) over (qiso,) or (qpar, qper), and for qparqper also the
    standard deviation of α_iso (for D_V).
    """
    lo, hi = _DESI_ALPHA_BOX
    F = np.atleast_2d(np.asarray(fisher_q, dtype=np.float64))
    m = np.atleast_1d(np.asarray(centre, dtype=np.float64))
    F = F if np.all(np.isfinite(F)) else np.zeros_like(F)
    try:
        cov = np.linalg.inv(F)
        informative = bool(np.all(np.isfinite(cov)) and np.all(np.diag(cov) > 0))
    except np.linalg.LinAlgError:
        informative = False

    if apmode == "qiso":
        from scipy.stats import truncnorm
        sd = float(np.sqrt(cov[0, 0])) if informative else np.inf
        if not np.isfinite(sd) or sd > 1e3 * (hi - lo):
            return np.array([0.5 * (lo + hi)]), np.array([[(hi - lo) ** 2 / 12.0]]), None
        a, b = (lo - m[0]) / sd, (hi - m[0]) / sd
        mean, var = truncnorm.stats(a, b, loc=m[0], scale=sd, moments="mv")
        return np.array([float(mean)]), np.array([[float(var)]]), None

    i_rng, a_rng = (lo, hi), (lo, hi)
    if informative and np.all(m > 0):
        m_iso, m_ap = m[0] ** (1 / 3) * m[1] ** (2 / 3), m[0] / m[1]
        J = np.array([[m_iso / (3 * m[0]), 2 * m_iso / (3 * m[1])],
                      [1.0 / m[1], -m[0] / m[1] ** 2]])
        sd_a = np.sqrt(np.diag(J @ cov @ J.T))
        win_i = (max(lo, m_iso - n_sigma * sd_a[0]), min(hi, m_iso + n_sigma * sd_a[0]))
        win_a = (max(lo, m_ap - n_sigma * sd_a[1]), min(hi, m_ap + n_sigma * sd_a[1]))
        if win_i[0] < win_i[1] and win_a[0] < win_a[1]:
            i_rng, a_rng = win_i, win_a

    cells = lambda r: r[0] + (np.arange(n_grid) + 0.5) * (r[1] - r[0]) / n_grid  # cell centres
    AI, AA = np.meshgrid(cells(i_rng), cells(a_rng), indexing="ij")
    QP, QR = AI * AA ** (2.0 / 3.0), AI * AA ** (-1.0 / 3.0)
    d = np.stack([QP - m[0], QR - m[1]], axis=-1)
    logw = -0.5 * np.einsum("...i,ij,...j->...", d, F, d)
    w = np.exp(logw - np.max(logw))
    w /= w.sum()
    mean = np.array([np.sum(w * QP), np.sum(w * QR)])
    dp, dr = QP - mean[0], QR - mean[1]
    cov_post = np.array([[np.sum(w * dp * dp), np.sum(w * dp * dr)],
                         [np.sum(w * dp * dr), np.sum(w * dr * dr)]])
    sd_iso = float(np.sqrt(np.sum(w * (AI - np.sum(w * AI)) ** 2)))
    return mean, cov_post, sd_iso


def fixed_template_sigmas(gen, info, info_fid, hrdrag, N):
    """σ of the measurement a DESI-fiducial analysis makes of universe θ (bao/§127).

    1. The truth's data vector and covariance, in DESI's fiducial coordinates:
       θ's template evaluated at the AP remap q' = D_θ / D_fid (Mpc/h), with θ's
       own nuisances (b1, Σs from θ's P_lin and f).
    2. The fixed fiducial template fitted to it: α, b1, dbeta, Σs, broadband
       marginalised, Table 5 priors centred on the fiducial analysis's values.
       Started from the q the truth implies, α = (D/r_d)_θ / (D/r_d)_fid, with b1
       and dbeta rescaled by σ8 and fσ8 so the amplitude and growth match.
    3. The Fisher of that analysis at its best fit (at χ²_min ~ 1-15 it agrees
       with the full χ² Hessian to ~1%; see §127), as a Gaussian likelihood times
       Table 5's flat α box: the posterior DESI's fit would quote. Identical to the
       Fisher wherever the BAO is detected; bounded by the box where it is not.

    σ(D/r_d) = σ_α × (D/r_d)_fid, then normalised to the sampled hrdrag exactly as
    `core.fid_over_rd` does for the truth, so σ ∝ 1/hrdrag is kept exactly.
    """
    tracer, bundle, apmode = gen.tracer, gen.bundle, gen.apmode
    P_true, P_fid = dict(info["params"]), dict(info_fid["params"])
    tmpl_true, tmpl_fid = info["template"], info_fid["template"]

    native_true = _native_xi_theory(tracer, bundle, tmpl_true)
    a_true = _template_frame(native_true, tmpl_true, P_true)
    a_fid = _template_frame(_native_xi_theory(tracer, bundle, tmpl_fid), tmpl_fid, P_fid)

    remap = _q_params(apmode, a_true["DH"] / a_fid["DH"], a_true["DM"] / a_fid["DM"])
    alpha_par, alpha_per = a_true["DHr"] / a_fid["DHr"], a_true["DMr"] / a_fid["DMr"]
    cov = gen.grieb_cov(info, N_tracers=N, extra_params=remap)
    # Checked here too so the fit's Cholesky never sees it (bao/§133).
    require_positive_definite(cov, "config-space xi covariance")
    data = _xi_predictor(native_true, bundle)({**P_true, **remap})

    start = {**P_fid, "b1": P_true["b1"] * a_true["sigma8"] / a_fid["sigma8"],
             **_q_params(apmode, alpha_par, alpha_per)}
    if apmode != "qiso":
        start["dbeta"] = a_true["fsigma8"] / a_fid["fsigma8"]
    best, chi2 = fit_fixed_template(tracer, apmode, bundle, tmpl_fid, data, cov,
                                    start, prior_centre=P_fid)

    out = bundle_fisher_sigmas(tracer, cov_override=cov, info=info_fid, bundle=bundle,
                               data_release=gen.data_release, centre=best)
    if apmode == "qiso":
        mean_q, cov_q, _ = alpha_box_posterior(apmode, [best["qiso"]], out["fisher_q"])
    else:
        mean_q, cov_q, sd_iso = alpha_box_posterior(
            apmode, [best["qpar"], best["qper"]], out["fisher_q"])
    # Normalisation to the sampled hrdrag (r_d as a unit, core.fid_over_rd).
    DH_t, DM_t, DV_t = core.fid_over_rd(tmpl_true, info["rd"] * core._H_FID)
    norm = DH_t / a_true["DHr"]
    DH_f, DM_f, DV_f = a_fid["DHr"] * norm, a_fid["DMr"] * norm, a_fid["DVr"] * norm

    res = {"DH_over_rd_fid": DH_t, "DM_over_rd_fid": DM_t, "DV_over_rd_fid": DV_t,
           "apmode": apmode, "cov_q": cov_q, "template": "desi_fiducial",
           "chi2_min": chi2, "n_data": int(data.size)}
    # α bias: the fit's best-fit α against the truth's. The posterior mean would also
    # carry the flat-in-α prior's volume shift (~3e-4 even at the fiducial), which is
    # not a template effect.
    if apmode == "qiso":
        alpha_iso = alpha_par ** (1.0 / 3.0) * alpha_per ** (2.0 / 3.0)
        sig = float(np.sqrt(cov_q[0, 0]))
        res.update(DH_over_rs=sig * DH_f, DM_over_rs=sig * DM_f, DV_over_rs=sig * DV_f,
                   alpha_bias_iso=float(best["qiso"] / alpha_iso - 1.0))
    else:
        sp, sr = float(np.sqrt(cov_q[0, 0])), float(np.sqrt(cov_q[1, 1]))
        rho = float(np.clip(cov_q[0, 1] / max(sp * sr, 1e-30), -core._RHO_CLIP, core._RHO_CLIP))
        res.update(DH_over_rs=sp * DH_f, DM_over_rs=sr * DM_f, DV_over_rs=sd_iso * DV_f,
                   rho_DH_DM=rho, cov_DH_DM=rho * sp * DH_f * sr * DM_f,
                   alpha_bias_par=float(best["qpar"] / alpha_par - 1.0),
                   alpha_bias_per=float(best["qper"] / alpha_per - 1.0))
    return res


# Per-tracer emulator targets (see core.emulator_target_names).
XI_SIGMA_TARGET_NAMES = core.ANISO_EMULATOR_TARGET_NAMES  # legacy alias

# Per-worker-process generator cache: building an XiSigmaGenerator loads the DESI
# bundle + builds the Bessel basis (the costly one-time setup), so each spawn
# worker constructs it once for its tracer and reuses it across all samples.
_XI_GEN_CACHE: Dict[str, "XiSigmaGenerator"] = {}


def xi_sigma_generator(tracer, data_release="dr1"):
    """The per-process cached XiSigmaGenerator the label worker uses. The
    closure test reads it through here too, so both share one instance."""
    cache_key = (tracer, data_release)
    gen = _XI_GEN_CACHE.get(cache_key)
    if gen is None:
        gen = XiSigmaGenerator(tracer, data_release=data_release)
        _XI_GEN_CACHE[cache_key] = gen
    return gen


def xi_sigma_task(args_tuple):
    """The label generator's config-space σ for one `_worker_xi_sigma` task
    tuple, as sigma_triplet's full dict (triplet, ρ, fiducial D/rd) rather than
    projected onto emulator targets. The worker is this plus
    `core.fisher_sigmas_to_emulator_targets`; the closure test calls it
    directly (`desi_reference._prod_config_targets`) so the two cannot drift."""
    sample, tracer, data_release = args_tuple[:3]
    z_eff = args_tuple[3] if len(args_tuple) > 3 else None
    fixed_template = bool(args_tuple[4]) if len(args_tuple) > 4 else False
    gen = xi_sigma_generator(tracer, data_release)
    N_tracers = sample.get("N_tracers")
    cosmo_overrides = {k: v for k, v in sample.items() if k != "N_tracers"}
    return gen.sigma_triplet(N_tracers=N_tracers, z_eff=z_eff,
                             fixed_template=fixed_template, **cosmo_overrides)


# Per-sample fit diagnostics of the fixed-template analysis (bao/§127), saved beside
# the labels as fit_<name>: chi2_min flags where DESI's fiducial template cannot
# describe the truth, alpha_bias_* is the offset of the measured centre.
FIT_DIAGNOSTICS = ("chi2_min", "alpha_bias_par", "alpha_bias_per", "alpha_bias_iso")


def _worker_xi_sigma(args_tuple):
    """Config-space worker for the unified emulator generator. Maps a sample
    {N_tracers + cosmo} to per-tracer emulator targets via a cached per-process
    XiSigmaGenerator. Top-level + picklable for the spawn Pool. Returns
    (sample, target_vals, tb_str) — tb_str None on success."""
    sample, tracer, data_release = args_tuple[:3]
    try:
        s = xi_sigma_task(args_tuple)
        target_vals = core.fisher_sigmas_to_emulator_targets(s, tracer, data_release)
        if not all(np.isfinite(v) for v in target_vals):
            return None, None, "non-finite target values"
        diag = {f"fit_{k}": s[k] for k in FIT_DIAGNOSTICS if k in s}
        return sample, target_vals, None, diag
    except Exception:
        import traceback
        return None, None, traceback.format_exc()


# ===========================================================================
# §4  Native ξ-theory + MCMC  (the config-space posterior estimator DESI uses)
# ===========================================================================
def build_native_theory_mcmc(tracer, apmode, cosmology=None):
    """Build (info, native ξ-theory, bundle) for the MCMC path.

    Uses the same fiducial (_FID) as the Fisher / Grieb-cov path, and derives
    z_eff at DR1's N as the label generator does (bao/§124).
    """
    cfg = get_tracer_config(tracer, data_release="dr1")
    theta, hrdrag_eff = core._to_bao_cosmo_params(
        {**core.PARAM_DEFAULTS, **core.resolve_cosmology(cosmology)})
    _n = _get_ntracers(tracer)
    info = core.build_bao_likelihood(
        N_tracers=_n, theta_cosmo=theta, hrdrag=hrdrag_eff,
        tracer_bin=tracer, zrange=cfg["zrange"],
        z_eff=effective_redshift(tracer, n_tracers=_n, data_release="dr1"),
        area=_tracer_area(tracer), apmode=apmode,
    )
    info["likelihood"](**info["params"])
    template = info["template"]
    bundle = load_bundle(tracer)
    smoothing = float(cfg["smoothing_scale"])

    # Use bundle's theory s grid; output ells=0,2,4 to match bundle W layout.
    native = DampedBAOWigglesTracerCorrelationFunctionMultipoles(
        s=bundle["th_s"][0], ells=tuple(bundle["th_ells"]),
        template=template, mode="recsym", smoothing_radius=smoothing,
        model="fog-damping",
    )
    return info, native, bundle


def _chi2_marg(residual, C_inv, BB):
    C_inv_r = C_inv @ residual
    C_inv_BB = C_inv @ BB
    A = BB.T @ C_inv_BB
    b = BB.T @ C_inv_r
    return float(residual @ C_inv_r - b @ np.linalg.solve(A, b))


def _predict(native, bundle, params):
    # Set theory params (only those native exposes)
    native_param_names = {p.name for p in native.all_params}
    p = {k: v for k, v in params.items() if k in native_param_names}
    # Pin all BB params on the native theory to zero (we Schur-marg them externally)
    for q in native.all_params:
        if (q.name.startswith("al") or q.name.startswith("bl")):
            p[q.name] = 0.0
    native(**p)
    xi = np.asarray(native.corr, dtype=np.float64)  # (n_ells, n_th_s)
    xi_flat = np.concatenate([xi[i] for i in range(xi.shape[0])])
    return bundle["W"] @ xi_flat


# DESI Adame+24 canonical prior centers (used by BAOFit reductions)
# DESI 2024 III Table 6 POST-reconstruction damping centres (this is a post-recon
# BAO fit), and Table 5's sigma_s centre of 2.0. Until bao/§125 the LRG and ELG
# entries carried the PRE-recon columns (4.5, 9.0 / 8.5) and QSO a mix (3.0, 9.0);
# only BGS was right. Used only by `make_log_prob(desi_canonical_priors=True)`,
# a validation option -- training labels centre the priors on our physics values.
_DESI_CANONICAL_CENTERS = {
    "BGS":       {"sigmapar": 8.0, "sigmaper": 3.0, "sigmas": 2.0},
    "QSO":       {"sigmapar": 6.0, "sigmaper": 3.0, "sigmas": 2.0},
    "LRG1":      {"sigmapar": 6.0, "sigmaper": 3.0, "sigmas": 2.0},
    "LRG2":      {"sigmapar": 6.0, "sigmaper": 3.0, "sigmas": 2.0},
    "LRG3_ELG1": {"sigmapar": 6.0, "sigmaper": 3.0, "sigmas": 2.0},
    "ELG2":      {"sigmapar": 6.0, "sigmaper": 3.0, "sigmas": 2.0},
}


def make_log_prob(info, native, bundle, apmode, tracer,
                  bb_powers=(-3, -2, -1, 0, 1),
                  alpha_low=0.8, alpha_high=1.2,
                  desi_canonical_priors=False,
                  freeze_nuisance=False,
                  bb_basis="default"):
    """Log-posterior for the config-space MCMC, broadband marginalised analytically.

    `bb_basis`:
      "desi_pcs2"    DESI 2024 III's configuration-space broadband, the one the
                     Fisher labels use (`bundle_fisher_sigmas`, bao/§125): the
                     b_{ell,0}, b_{ell,2} polynomial columns plus the a_{2,0},
                     a_{2,1} quadrupole spline columns. The spline columns depend
                     only on the template's r_d, which is fixed for a chain.
      "desi_adame24" the polynomial half alone -- what this path and the Fisher
                     both used before bao/§125. Kept to reproduce old chains.
      "default"      the 5-term polynomial `bb_powers`.
    """
    if bb_basis in ("desi_adame24", "desi_pcs2"):
        bb_powers = (0, 2)
    elif bb_basis != "default":
        raise ValueError(f"unknown bb_basis {bb_basis!r}")
    data = np.concatenate(bundle["obs_data"])
    n_data = data.size
    cov_sym = 0.5 * (bundle["cov"] + bundle["cov"].T)
    C_inv = np.linalg.inv(cov_sym)
    BB = globals()["bb_basis"](bundle["obs_ells"], bundle["obs_s"], n_data, powers=bb_powers)
    if bb_basis == "desi_pcs2":
        BB = np.concatenate([BB, pcs2_spline_columns(info["template"], bundle)], axis=1)

    if freeze_nuisance:
        if apmode == "qiso":
            param_names = ["qiso", "b1"]
        else:
            param_names = ["qpar", "qper", "b1"]
    elif apmode == "qiso":
        # ξ₀-only data cannot constrain RSD. Match desilike's auto-fix
        # for ells=(0,) (bao.py:85): drop dbeta from the parameter space
        # entirely. Otherwise its weak window-induced coupling to ξ₀ inflates
        # qiso's Schur-marginalized uncertainty in the Fisher comparison
        # without changing the true posterior on qiso. DESI Adame+24 takes
        # the same approach for sparse/qiso fits.
        param_names = ["qiso", "b1", "sigmas", "sigmapar", "sigmaper"]
    else:
        param_names = ["qpar", "qper", "b1", "dbeta", "sigmas", "sigmapar", "sigmaper"]

    # Build fid for ALL relevant params (sampled or pinned), so freeze_nuisance can pin to fid.
    full_names = ["qiso", "qpar", "qper", "b1", "dbeta", "sigmas", "sigmapar", "sigmaper"]
    fid = {}
    for p in full_names:
        if p in info["params"]:
            fid[p] = float(info["params"][p])
        else:
            for q in info["likelihood"].all_params:
                if q.name == p:
                    fid[p] = float(q.value); break

    if desi_canonical_priors:
        overrides = _DESI_CANONICAL_CENTERS.get(tracer, {})
        for p, val in overrides.items():
            if p in fid:
                fid[p] = float(val)

    # Prior config aligned with Fisher (`bundle_fisher_sigmas`) + DESI 2024 III:
    #   - Σ_⊥ ~ N(fid, 1), Σ_par ~ N(fid, 2), σ_s ~ N(fid, 2) (Table 5)
    #   - b1, dbeta: NO informative prior; hard bounds set wide enough to be
    #     fully inactive at >10σ from any posterior in this analysis.
    #   - q: flat in [alpha_low, alpha_high]
    # Goal: MCMC posterior σ should differ from Fisher σ only via non-Gaussianity
    # of the likelihood, NOT via the prior shape. So bounds are sized to never
    # truncate the posterior tails. Earlier dbeta bound [-5, 5] was active for
    # sparse tracers (qiso, ξ₀-only) where the data weakly constrains RSD;
    # widened to [-50, 50] makes it inactive while keeping the sampler stable.
    prior_widths = dict(_DESI_PRIOR_SCALE)   # one definition (DESI 2024 III Table 5)
    sigma_hard_max = {"sigmas": 50.0, "sigmapar": 50.0, "sigmaper": 50.0}

    def log_prior(theta):
        d = dict(zip(param_names, theta))
        for q in ("qiso", "qpar", "qper"):
            if q in d and not (alpha_low < d[q] < alpha_high):
                return -np.inf
        for p, hi in sigma_hard_max.items():
            # Σ positivity is a physical requirement (negative damping = nonsense);
            # 1e-3 floor is for numerical safety, never active in practice.
            if p in d and not (1e-3 < d[p] < hi): return -np.inf
        if "b1" in d and not (0.05 < d["b1"] < 20.0): return -np.inf
        if "dbeta" in d and not (-50.0 < d["dbeta"] < 50.0): return -np.inf
        lp = 0.0
        for p, w in prior_widths.items():
            if p in d:
                lp += -0.5 * ((d[p] - fid[p]) / w) ** 2
        return lp

    # All nuisances we want to pin to fid when frozen (or pass-through when sampled).
    all_nuisances = ["dbeta", "sigmas", "sigmapar", "sigmaper"]

    def log_prob(theta):
        lp = log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        params = {**info["params"]}
        for nu in all_nuisances:
            if nu not in params and nu in fid:
                params[nu] = fid[nu]
        for name, val in zip(param_names, theta):
            params[name] = float(val)
        try:
            pred = _predict(native, bundle, params)
            residual = data - pred
            chi2 = _chi2_marg(residual, C_inv, BB)
        except Exception:
            return -np.inf
        if not np.isfinite(chi2):
            return -np.inf
        return lp - 0.5 * chi2

    return log_prob, param_names, fid


if __name__ == "__main__":
    # Default __main__ runs the cheap shot-noise normalization self-check.
    # The heavy config-space MCMC CLI lives in mcmc.py --space config.
    ok = _validate_shotnoise_limit()
    sys.exit(0 if ok else 1)
