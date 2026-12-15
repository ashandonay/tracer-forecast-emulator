"""Fourier-space ShapeFit Fisher backend.

Single-bin Fisher forecast in P(k)-space with the Gaussian (FKP + SSC)
covariance built by ``core.build_shapefit_likelihood``. Owns the ShapeFit
Fisher reduction (marginalize all nuisances -> 4x4 covariance of
(qiso, qap, df, dm) -> physical basis (qiso, qap, f_sigmar, m)), the
sigma/rho target decomposition, and the picklable multiprocessing workers.

Entry points
------------
* run_fisher(sample, ...)          -> dict of the 10 sigma_/rho_ targets
* _worker_run_fisher_targets       : picklable spawn-Pool worker
  (the training-data CLI is generate_covar_data.py)
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import traceback
import warnings
from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np

warnings.filterwarnings("ignore")


from tracer_forecast_emulator.fisher_guard import (  # noqa: F401 (NonPositiveFisher re-exported)
    NonPositiveFisher,
    cov_keep_from_fisher,
    fisher_matrix,
)
from tracer_forecast_emulator.shapefit import desi_reference
from tracer_forecast_emulator.util import describe_value, resolved_call

from tracer_forecast_emulator.shapefit import core as sf_core

TARGET_NAMES = sf_core.TARGET_NAMES
_PHYS_NAMES = sf_core._PHYS_NAMES

# Internal desilike parameter names of the ShapeFit block (template basis).
_SF_INTERNAL = ["qiso", "qap", "df", "dm"]

# Builder arguments that vary along the design grid by construction, so they
# describe a SAMPLE, not the build. Excluded from `build_args`.
_PER_SAMPLE_ARGS = ("N_tracers", "theta_cosmo")


# ===========================================================================
# Fisher reduction: shared with bao (tracer_forecast_emulator.fisher_guard).
# ===========================================================================
def _cov_keep_from_fisher_matrix(
    F_matrix: np.ndarray,
    all_names: List[str],
    keep_names: List[str],
) -> np.ndarray:
    """Marginalized covariance of ``keep_names`` from a full Fisher matrix
    (Cholesky Schur solve; marginalizes every other parameter in the slice).
    Raises `NonPositiveFisher` for a matrix that is not positive definite."""
    return cov_keep_from_fisher(F_matrix, all_names, keep_names)


def _mean_map(info: Dict) -> Dict[str, float]:
    """The factors of `sf_core.mean_convention`, or the template's own map when
    the build carries none.

    Every `build_shapefit_likelihood` returns `to_mean`; a hand-assembled dict
    without it reduces with the template's own map, which is the mean
    convention up to the extractor's own f_sigmar when the template is DESI's
    fiducial.
    """
    conv = info.get("to_mean")
    if conv is None:
        return {"qiso": 1.0, "qap": 1.0, "f_sigmar": float(info["f_sigmar_fid"]),
                "m": 0.0, "j_m": 1.0}
    return conv


def to_mean_basis(qiso, qap, df, dm, info: Dict):
    """Template parameters -> (qiso, qap, f_sigmar, m) in the mean labels'
    convention, exactly (`sf_core.mean_convention`). Broadcasts, so the MCMC
    maps its chains through it sample by sample."""
    conv = _mean_map(info)
    c = desi_reference._SF_DM_COEFF
    jm = float(conv["j_m"])
    return (np.asarray(qiso) * conv["qiso"],
            np.asarray(qap) * conv["qap"],
            conv["f_sigmar"] * np.asarray(df) * np.exp(c * jm * np.asarray(dm)),
            conv["m"] + jm * np.asarray(dm))


def _sf_fisher_reduction(info: Dict, return_full: bool = False):
    """Fisher for one likelihood -> marginalized 4x4 covariance in the
    PHYSICAL basis (qiso, qap, f_sigmar, m) of the MEAN labels.

    desilike's ShapeFit template varies (qiso, qap, df, dm) internally, around
    a template at theta. The covariance labels are the covariance of the
    quantities the mean labels -- DESI's compressed parameters of theta against
    the DESI fiducial -- are in, so they mean the same thing as bao's sigma(D/r_d).
    The map is `to_mean_basis` (`sf_core.mean_convention`): a diagonal rescale
    of the q's by q_DESI(theta) / q_centre, and for (f_sigmar, m)

        f_sigmar = F * df * exp(c * j_m * dm),   c = _SF_DM_COEFF
        m        = m_DESI(theta) + j_m * dm

    with F = DESI's f_sigmar at theta and j_m the slope transfer to DESI's
    pivot. `df * f_sigmar_fid` alone is m-INDEPENDENT, while DESI's published
    f sigma_s8 is not (Eq. 4.10, d ln(f sigma_s8)/dm = 0.75577), so the
    Jacobian is SHEARED, not diagonal:

        J = [[j_iso, 0,     0,                  0],
             [0,     j_ap,  0,                  0],
             [0,     0,     F e^{c j_m dm},     c j_m F df e^{c j_m dm}],
             [0,     0,     0,                  j_m]]

    Linearised at `params`, the same Gaussian approximation DESI apply in
    Appendix A. A diagonal f_sigmar row would put rho(f_sigmar, m)
    sign-flipped against DESI on five of six tracers. For the labels the point
    is the truth (df = 1, dm = 0); the fixed-template analysis reduces at a best
    fit nowhere near it, which is why df and dm are read from `params`.

    With ``return_full``, also returns (F_full, all_names) -- the Fisher over
    EVERY varied parameter, nuisances included. The MCMC needs that to shape
    its walker ball: the 4x4 reduction has already marginalized away
    the nuisance directions that the sampler actually has to explore.
    """
    params = info["params"]
    # Raises NonPositiveFisher if the data covariance is not positive definite.
    F_full, all_names = fisher_matrix(info["likelihood"], params)
    missing = [p for p in _SF_INTERNAL if p not in all_names]
    if missing:
        raise ValueError(
            f"ShapeFit params {missing} not in Fisher slice {all_names}"
        )

    cov_sf = _cov_keep_from_fisher_matrix(F_full, all_names, _SF_INTERNAL)

    conv = _mean_map(info)
    c = desi_reference._SF_DM_COEFF
    jm = float(conv["j_m"])
    df_at = float(params.get("df", 1.0))
    dm_at = float(params.get("dm", 0.0))
    e = np.exp(c * jm * dm_at)
    J = np.diag([float(conv["qiso"]), float(conv["qap"]),
                 float(conv["f_sigmar"]) * e, jm])
    J[2, 3] = c * jm * float(conv["f_sigmar"]) * df_at * e
    cov_phys = J @ cov_sf @ J.T
    if return_full:
        return cov_phys, F_full, all_names
    return cov_phys


def fisher_cov_to_emulator_targets(cov_phys: np.ndarray) -> List[float]:
    """4x4 physical covariance -> [sigma_qiso, sigma_qap, sigma_f_sigmar,
    sigma_m, rho_* x 6] in TARGET_NAMES order (mirrors
    bao_core.fisher_sigmas_to_emulator_targets: sigma/rho marginals with the
    rho clip, PSD-safe per 2x2 block)."""
    cov_phys = np.asarray(cov_phys, dtype=np.float64)
    sigmas = np.sqrt(np.clip(np.diag(cov_phys), 0.0, None))
    out = [float(s) for s in sigmas]
    for i, j in zip(sf_core._TRIU_I, sf_core._TRIU_J):
        denom = max(float(sigmas[i] * sigmas[j]), 1e-30)
        rho = float(np.clip(cov_phys[i, j] / denom, -sf_core._RHO_CLIP,
                            sf_core._RHO_CLIP))
        out.append(rho)
    return out


# ===========================================================================
# Fixed-DESI-fiducial-template analysis (bao's fixed_template_fisher is the twin)
# ===========================================================================
# Exactly linear in the model, verified to 5e-13 by a three-point test on every
# one of them (test_fixed_fiducial_template.py). They are marginalized in closed
# form rather than fitted: with a Gaussian prior N(0, s^2) on a linear direction
# B, marginalizing is C -> C + B diag(s^2) B^T, which is exact and costs one
# model evaluation per parameter instead of a fit dimension each.
# b2p and bsp are NOT linear (ratio ~2) and are fitted.
_LINEAR_NUISANCES = ("alpha0p", "alpha2p", "alpha4p", "sn0p", "sn2p", "sn4p")


# The fiducial Cosmology and the AP dilation live in core, beside the
# fiducial-coordinates build that uses them.
_fid_cosmology = sf_core.fiducial_cosmology


def _ap_remap(cosmo_t, cosmo_f, z: float) -> Dict[str, float]:
    """`sf_core.fiducial_dilation` of universe `cosmo_t` in `cosmo_f`'s coordinates."""
    return sf_core.fiducial_dilation(cosmo_t, z, cosmo_f=cosmo_f)


def _truth_compressed(sample: Dict[str, float], tracer_bin: str,
                      z_eff: float) -> Dict[str, float]:
    """(qiso, qap, f_sigmar, m) of θ against the fiducial -- DESI's definition,
    from the same extractor the MEAN labels use, so the bias diagnostics below
    are measured against the mean pipeline rather than a second convention.

    The extractor is cached on z rounded to `_MEAN_Z_QUANTUM` decimals, so these
    sit at a marginally different redshift from the data vector's exact z_eff.
    Measured floor on the comparison: 1.2e-6 in qap, four orders below the
    biases the fixed-template analysis finds.
    """
    extractor = _get_mean_extractor(tracer_bin, z_eff)
    extractor(**sf_core._to_mean_extractor_params(sample))
    extractor.get()
    return {"qiso": float(extractor.qiso), "qap": float(extractor.qap),
            "f_sigmar": float(desi_reference.fix_desilike_fsigmar(
                extractor.f_sigmar, extractor.dm)),
            "m": float(extractor.dm)}


def fixed_template_fisher(
    sample: Dict[str, float],
    tracer_bin: str = "LRG2",
    zrange: Tuple[float, float] | None = None,
    z_eff: float | None = None,
    param_defaults: Dict[str, float] | None = None,
    area: float | None = None,
    data_release: str = "dr1",
    wmatrix=None,
    theory_cls=None,
    theory_kwargs: Dict | None = None,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """σ of the measurement a DESI-fiducial ShapeFit analysis makes of universe θ.

    The ShapeFit counterpart of bao's fixed-template analysis, in the compressed basis
    (qiso, qap, f_sigmar, m):

    1. **The truth.** θ's own likelihood build supplies θ's template, its REPT
       theory and its covariance. Both are evaluated at the AP remap
       q = D_θ/D_fid, i.e. in DESI-fiducial coordinates. The data vector is θ's
       exact model, not a ShapeFit compression of it.
    2. **The analysis.** The likelihood built on the FIDUCIAL template, carrying
       the truth's covariance, is fitted to that data vector over
       (qiso, qap, df, dm, b1p, b2p, bsp) inside the likelihood's own flat
       bounds -- DESI's box, qiso/qap ∈ [0.8, 1.2] among them. The six linear
       nuisances are marginalized in closed form (`_LINEAR_NUISANCES`).
    3. **σ.** desilike's Fisher of that likelihood at the best fit, reduced to
       the physical 4x4 with the Jacobian evaluated AT the best fit.

    Returns (targets, diagnostics). `targets` is `run_fisher`'s dict; the
    diagnostics carry the fit's chi2_min, the bias in each compressed parameter
    against the mean pipeline's extractor, and whether the fit sat on a bound.

    Where θ is far from the fiducial the fixed template cannot describe it: the
    fit hits DESI's box, chi2_min explodes, and the σ is the width of a
    likelihood at a boundary rather than a measurement. That is a property of
    the analysis, not a failure of this function -- read the diagnostics before
    reading the σ (BAO behaves the same, which is why the labels keep the
    template at θ).
    """
    from scipy.optimize import least_squares
    from tracer_forecast_emulator import util

    if param_defaults:
        sample = {**param_defaults, **sample}
    N_tracers = float(sample["N_tracers"])
    # z_eff and θ's cosmology are needed BEFORE either build: the AP remap is
    # evaluated at z_eff between θ and the fiducial, and it is the truth build's
    # `cov_params`. z_eff is then passed to both builds so all three agree.
    if z_eff is None:
        z_eff = float(util.effective_redshift(
            tracer_bin, n_tracers=N_tracers, data_release=data_release))
    from desilike.theories.primordial_cosmology import get_cosmo
    cosmo_t = get_cosmo(("DESI", dict(sf_core._to_shapefit_cosmo_params(sample))))
    fid = _fid_cosmology()
    remap = _ap_remap(cosmo_t, fid["cosmo"], float(z_eff))

    # Both builds go through `build_prod_likelihood`, the one build behind the
    # labels, so the configuration -- windowed covariance AND the window on the
    # derivatives, the area, the conversion -- is specified once. A missing
    # `wmatrix` resolves to the production window rather than raising.
    build = dict(tracer_bin=tracer_bin, zrange=zrange, z_eff=float(z_eff),
                 area=area, data_release=data_release, wmatrix=wmatrix)
    if theory_cls is not None:
        build["theory_cls"] = theory_cls
    if theory_kwargs is not None:
        build["theory_kwargs"] = theory_kwargs

    # --- 1. the truth, in fiducial coordinates ----------------------------
    info_t = build_prod_likelihood(sample, cov_params=remap, **build)
    cov_t = np.asarray(info_t["cov_components"]["C_total"], dtype=np.float64)
    # Evaluate through the LIKELIHOOD, the pipeline root. Calling the observable
    # or the theory directly re-roots the pipeline and drops what the build set
    # on it.
    info_t["likelihood"](**{**info_t["params"], **remap})
    data = np.array(info_t["observable"].flattheory, dtype=np.float64)

    # --- 2. the fiducial-template analysis --------------------------------
    info_f = build_prod_likelihood(
        {**sf_core.PARAM_DEFAULTS, **sf_core.FIDUCIAL_SAMPLE, "N_tracers": N_tracers},
        cov_override=cov_t, **build)
    like, obs_f = info_f["likelihood"], info_f["observable"]
    varied = {str(p): p for p in like.varied_params}
    fitted = [n for n in varied if n not in _LINEAR_NUISANCES]

    # Every parameter pinned on every call: desilike keeps an unpassed parameter
    # at whatever the previous call left it at, which silently makes a linear
    # direction look curved.
    base = {"qiso": 1.0, "qap": 1.0, "df": 1.0, "dm": 0.0,
            **{n: 0.0 for n in varied if n not in ("qiso", "qap", "df", "dm")},
            **{k: float(v) for k, v in info_f["params"].items() if k in varied}}

    def model(p: Dict[str, float]) -> np.ndarray:
        like(**{**base, **p})
        return np.array(obs_f.flattheory, dtype=np.float64)

    # Closed-form marginalization of the linear nuisances, at their prior widths.
    m0 = model({})
    B = np.stack([model({n: 1.0}) - m0 for n in _LINEAR_NUISANCES], axis=1)
    s_prior = np.array([float(varied[n].prior.scale) for n in _LINEAR_NUISANCES])
    C_eff = cov_t + (B * s_prior ** 2) @ B.T
    L = np.linalg.cholesky(0.5 * (C_eff + C_eff.T))

    # --- the fit ----------------------------------------------------------
    truth = _truth_compressed(sample, tracer_bin, float(z_eff))
    c_dm = desi_reference._SF_DM_COEFF
    # m IS desilike's dm (sf_core.MEAN_TARGET_NAMES), so no m_fid offset: the
    # template's own m_fid is a different zero-point (-0.67 on LRG2) and adding
    # it would put this diagnostic in a convention the mean labels do not use.
    dm_start = truth["m"]
    start = {
        "qiso": truth["qiso"], "qap": truth["qap"], "dm": dm_start,
        "df": truth["f_sigmar"] / (float(info_f["f_sigmar_fid"])
                                   * float(np.exp(c_dm * dm_start))),
        # b1p is the physical combination b1 sigma8(z), so the truth's value is
        # the one the fiducial-template fit should land on, not the fiducial's.
        "b1p": float(info_t["params"].get("b1p", base.get("b1p", 1.0))),
    }
    lo = np.array([float(varied[n].prior.limits[0]) for n in fitted])
    hi = np.array([float(varied[n].prior.limits[1]) for n in fitted])
    x0 = np.clip(np.array([float(start.get(n, base[n])) for n in fitted]), lo, hi)
    # Gaussian priors on the fitted nuisances (b2p, bsp) enter as residuals.
    gauss = {n: (float(varied[n].prior.loc), float(varied[n].prior.scale))
             for n in fitted if getattr(varied[n].prior, "dist", None) == "norm"}

    def residuals(x: np.ndarray) -> np.ndarray:
        p = dict(zip(fitted, x))
        r = np.linalg.solve(L, data - model(p))
        return np.concatenate([r, [(p[n] - loc) / scale
                                   for n, (loc, scale) in gauss.items()]])

    sol = least_squares(residuals, x0, x_scale=np.maximum(np.abs(x0), 0.1),
                        bounds=(lo, hi), xtol=1e-10, ftol=1e-12)
    best = {**base, **dict(zip(fitted, sol.x))}
    at_bound = bool(np.any((sol.x <= lo + 1e-8) | (sol.x >= hi - 1e-8)))

    # --- 3. the Fisher at the best fit ------------------------------------
    # The fiducial build's own map to the mean labels' quantities: its template
    # is DESI's, so the factors are 1 and only f_sigmar's normalization (DESI's
    # f_sigmar at the fiducial) is carried, as the labels carry theirs.
    cov_phys = _sf_fisher_reduction({"likelihood": like, "params": best,
                                     "f_sigmar_fid": info_f["f_sigmar_fid"],
                                     "to_mean": info_f["to_mean"]})
    targets = dict(zip(TARGET_NAMES, fisher_cov_to_emulator_targets(cov_phys)))
    f_sigmar_best = (float(info_f["f_sigmar_fid"]) * best["df"]
                     * float(np.exp(c_dm * best["dm"])))
    m_best = float(best["dm"])
    targets.update(z_eff=float(z_eff), f_sigmar_fid=float(info_f["f_sigmar_fid"]),
                   m_fid=float(info_f["m_fid"]),
                   f_sigmar_ref=float(info_f["f_sigmar_ref"]),
                   template="desi_fiducial")
    diagnostics = {
        "fit_chi2_min": float(np.sum(sol.fun ** 2)),
        "fit_bias_qiso": float(best["qiso"] / truth["qiso"] - 1.0),
        "fit_bias_qap": float(best["qap"] / truth["qap"] - 1.0),
        "fit_bias_f_sigmar": float(f_sigmar_best / truth["f_sigmar"] - 1.0),
        # m is a tilt around zero, so an absolute difference, not a ratio.
        "fit_bias_m": float(m_best - truth["m"]),
        "fit_at_bound": float(at_bound),
    }
    return targets, diagnostics


def build_prod_likelihood(sample, tracer_bin="LRG2", windowed_cov=True,
                           wmatrix=None, zrange=None, z_eff=None, area=None,
                           data_release="dr1", resolution=3,
                           float_sigma_damp=True, kmax=None, **kwargs):
    """`build_shapefit_likelihood` for one SAMPLE, in the labels' own configuration.

    The single build behind every label: `run_fisher` calls it, and so does the
    regression harness. `build_shapefit_likelihood` itself takes theta_cosmo and
    allows the mixed window cells -- the window crossing is built out of them --
    so every caller that re-specified the conversion and the configuration would
    be a place the labels could drift away from.

    `windowed_cov=True` with `wmatrix=None` resolves the window here rather than
    raising: that pairing is the ONLY one the labels have been validated in,
    so a caller asking for the label cell should get it.

    `kmax` shortens the fit range (the loop-validity builds of `run_fisher`):
    the fit grid and the resolved window end there together. None leaves the
    builder's own k-range, and the call, exactly as they are.
    """
    if kmax is not None:
        kwargs["klim_spec"] = (sf_core._KLIM[0], float(kmax), sf_core._KLIM[2])
    if windowed_cov and wmatrix is None:
        from tracer_forecast_emulator.shapefit import window_matrix as _wmx
        wmatrix = (_wmx.fit_wmatrix(tracer_bin) if kmax is None
                   else _wmx.fit_wmatrix(tracer_bin, kmax=float(kmax)))
    call = dict(
        N_tracers=float(sample["N_tracers"]),
        theta_cosmo=sf_core._to_shapefit_cosmo_params(sample),
        tracer_bin=tracer_bin,
        windowed_cov=windowed_cov,
        wmatrix=wmatrix,
        zrange=zrange,
        z_eff=z_eff,
        area=area,
        data_release=data_release,
        resolution=resolution,
        float_sigma_damp=float_sigma_damp,
        **kwargs,
    )
    info = sf_core.build_shapefit_likelihood(**call)
    # Everything the builder actually resolved, defaults included, minus the
    # per-sample inputs: what DEFINES the build. The regression harness records
    # this instead of describing the configuration in words.
    info["build_args"] = resolved_call(sf_core.build_shapefit_likelihood, call,
                                       exclude=_PER_SAMPLE_ARGS)
    return info


def loop_valid_cov_phys(info, rebuild, loop_tau=sf_core.LOOP_TAU):
    """The labels' marginalized 4x4 with the loop-validity k_max applied.

    `info` is the full-range build (k_max = 0.2); `rebuild(kmax)` returns the
    same build with a shorter fit range. Returns (cov_phys, kmax_eff).

    Where the loop budget lasts to k = 0.2 -- the fiducial, and nearly all of
    the tempered priors -- this is `_sf_fisher_reduction(info)` and nothing
    else is built. Otherwise the continuous k_max (`core.loop_valid_kmax`)
    falls between two bin edges, and the 4x4 is interpolated linearly between
    the builds ending at those edges. Interpolating the covariance keeps it positive definite (a convex
    combination of two) and makes the labels continuous in the cosmology,
    where a whole-bin k_max would step them by up to ~20%.
    """
    # The full-range 4x4 is reduced only when it is used: where the loops
    # cut the range, the full-range covariance may be the non-positive-definite
    # one this rule exists to avoid.
    lot = info.get("loop_over_tree")
    kfull = float(sf_core._KLIM[1])
    if loop_tau is None or lot is None:
        return _sf_fisher_reduction(info), kfull
    k0, dk = float(sf_core._KLIM[0]), float(sf_core._KLIM[2])
    km = sf_core.loop_valid_kmax(lot[0], lot[1], tau=float(loop_tau),
                                 fit_kmin=k0, kmax=kfull, dk=dk)
    if km >= kfull - 1e-12:
        return _sf_fisher_reduction(info), kfull
    if rebuild is None:
        raise ValueError(
            "the loop-validity k_max needs rebuilds with the window resolved per "
            "k_max; pass wmatrix=None (the label cell) or loop_tau=None")
    n = (km - k0) / dk
    n_lo = int(np.floor(n + 1e-9))
    w = n - n_lo
    k_lo = k0 + n_lo * dk
    cov_lo = _sf_fisher_reduction(rebuild(k_lo))
    if w < 1e-9:
        return cov_lo, km
    k_hi = k_lo + dk
    cov_hi = _sf_fisher_reduction(info if k_hi >= kfull - 1e-12 else rebuild(k_hi))
    return (1.0 - w) * cov_lo + w * cov_hi, km


# ===========================================================================
# Sample -> targets
# ===========================================================================
def run_fisher(
    sample: Dict[str, float],
    tracer_bin: str = "LRG2",
    zrange: Tuple[float, float] | None = None,
    z_eff: float | None = None,
    param_defaults: Dict[str, float] | None = None,
    area: float | None = None,
    data_release: str = "dr1",
    resolution: int = 3,
    float_sigma_damp: bool = True,
    theory_cls=None,
    theory_kwargs: Dict | None = None,
    windowed_cov: bool = True,
    wmatrix=None,
    coords: str | None = None,
    loop_tau: float | None = sf_core.LOOP_TAU,
) -> Dict[str, float]:
    """Convert a sample dict (N_tracers + cosmo params) to the 10 emulator
    targets, plus bookkeeping extras (z_eff, f_sigmar_fid, m_fid, and
    f_sigmar_ref, the f_sigmar sigma(f_sigmar) is an error on).

    `coords=None` follows the windowing: DESI's fiducial coordinates, the
    labels', on the windowed path; theta's own (q = 1) on the unwindowed one,
    which has no fiducial-coordinates build. Same rule as bao's `run_fisher`.

    `windowed_cov` swaps the unwindowed Gaussian for the thecov survey-kernel
    construction and drops the SSC term. The kernels are frame-fixed
    at N=1.0 per tracer, so they are loaded once per worker process and cached;
    only the P contraction is redone per sample, and the shot-noise blocks are
    rescaled to the sample's density.

    Defaults to the production cell: `windowed_cov=True`, with the matching
    `wmatrix` resolved per tracer when none is passed, so the theory is
    convolved by the same survey window the covariance describes. Both halves
    or neither -- the covariance-only cell scores D_J 1.572, against 1.448 for
    no window at all and 0.828 for both, and the labels are checked in the
    both-on cell. `windowed_cov=False` (and no
    `wmatrix`) gives the unwindowed Gaussian + SSC arm.

    `loop_tau` sets the fit k_max where one-loop theory stops being a
    correction (`core.loop_valid_kmax`); the labels use `core.LOOP_TAU`, and
    None keeps k_max = 0.2 everywhere. It acts on the windowed REPT cell only,
    the one whose build reports the loop ratio. The extra `kmax_eff` entry
    records the fit k_max a sample got, and `mass_cut_at_floor` is 1 where the
    HOD has no halo mass cut that reaches the sample's density
    (`bao_core.mass_cut_at_floor`), else 0. The flag changes no target."""
    if coords is None:
        coords = "fiducial" if windowed_cov else "theta"
    if param_defaults:
        sample = {**param_defaults, **sample}

    N_tracers = float(sample["N_tracers"])
    theta_cosmo = sf_core._to_shapefit_cosmo_params(sample)

    kwargs = {}
    if theory_cls is not None:
        kwargs["theory_cls"] = theory_cls
    if theory_kwargs is not None:
        kwargs["theory_kwargs"] = theory_kwargs

    # Defaults to the PRODUCTION cell: `windowed_cov=True` with no
    # `wmatrix` resolves this tracer's window inside `build_prod_likelihood`,
    # so every caller (validate_forecast's checks, plot_ntracers_dependence)
    # gets the labels' cell without passing both halves. The one mixed pairing still reachable is a window beside an
    # UNWINDOWED covariance, and this path emits labels, so it refuses it.
    if wmatrix is not None and not windowed_cov:
        raise ValueError(
            "wmatrix without windowed_cov pairs convolved derivatives with an "
            "UNWINDOWED covariance -- the conv_only corner, not the production cell. "
            "Pass windowed_cov=True (the default), or drop wmatrix for the "
            "unwindowed arm.")

    build = dict(
        tracer_bin=tracer_bin, windowed_cov=windowed_cov,
        wmatrix=wmatrix, zrange=zrange, z_eff=z_eff, area=area,
        data_release=data_release, resolution=resolution,
        float_sigma_damp=float_sigma_damp, coords=coords, **kwargs,
    )
    info = build_prod_likelihood(sample, **build)

    # A caller-supplied window is built on the full fit grid, so a shorter
    # k_max cannot reuse it; the label cell resolves its window per k_max.
    rebuild = None
    if wmatrix is None:
        def rebuild(km):
            return build_prod_likelihood(sample, kmax=km, **build)
    cov_phys, kmax_eff = loop_valid_cov_phys(info, rebuild, loop_tau=loop_tau)
    target_vals = fisher_cov_to_emulator_targets(cov_phys)

    out = dict(zip(TARGET_NAMES, target_vals))
    out["kmax_eff"] = float(kmax_eff)
    out["mass_cut_at_floor"] = float(info["mass_cut_at_floor"])
    out["z_eff"] = float(info["z_eff"])
    out["f_sigmar_fid"] = float(info["f_sigmar_fid"])
    out["m_fid"] = float(info["m_fid"])
    out["f_sigmar_ref"] = float(info["f_sigmar_ref"])
    return out


# ===========================================================================
# Multiprocessing workers (top-level + picklable for the spawn Pool).
# Contract (core.generate_dataset): worker(task) -> (sample, target_vals,
# tb_str); sample None signals failure.
# ===========================================================================
def covar_task(args_tuple) -> Dict[str, float]:
    """The label generator's forecast for one task tuple, as `run_fisher`'s
    full dict -- the ten targets plus z_eff, f_sigmar_fid and m_fid -- rather
    than projected onto the target list.

    The worker is this plus the projection. The closure
    (`desi_reference._prod_covar_targets`) calls it directly because it needs
    the bookkeeping the targets drop, and calling the worker's own body is what
    keeps the two from drifting. Mirrors bao's `fisher_sigma_task`.

    The window is resolved inside `run_fisher` (per tracer, cached per process
    by `window_matrix.fit_wmatrix`), not shipped in the tuple: it depends only
    on the tracer and the fit grid, nothing about the design point.
    """
    (sample, tracer_bin, zrange, z_eff, param_defaults, area,
     data_release) = args_tuple[:7]
    # 8th element is `windowed_cov`, unpacked with a default so a
    # 7-element tuple from an older caller still works rather than raising in a
    # spawn worker, where the traceback is easy to lose.
    windowed_cov = bool(args_tuple[7]) if len(args_tuple) > 7 else False
    # 9th is `fixed_template` (the worker's), 10th the coordinates.
    coords = str(args_tuple[9]) if len(args_tuple) > 9 else "theta"
    # N_tracers reaches the frozen kernels through this call: `core` passes
    # `n_factor=bao_core._nz_scale_factor(...)` into `windowed_gaussian_cov`,
    # which applies the shot-noise block rescale (terms 9-13 x r, 14 x r^2). The
    # density axis comes with the windowing, not separately. The COSMOLOGY axis
    # enters through theta's spectrum, AP-remapped by q' = D_theta / D_fid: the
    # kernels are fiducial geometry, exact in fiducial coordinates (the `covar`
    # labels) and a coordinate mix only for coords='theta' (`bao_core.COORDS`).
    return run_fisher(
        sample, tracer_bin=tracer_bin, zrange=zrange, z_eff=z_eff,
        param_defaults=param_defaults, area=area, data_release=data_release,
        windowed_cov=windowed_cov, coords=coords,
    )


def _worker_run_fisher_targets(args_tuple):
    """Covar worker: `covar_task` projected onto the emulator targets, or the
    fixed-template analysis when the 9th element asks for it.

    The task tuple carries `data_release` (as the mean worker's always has):
    without it this fell back to run_fisher's data_release="dr1" default, so a
    dr2 run would have been saved under dr2/ while being generated from dr1
    n(z) slices and the dr1 z_eff."""
    fixed_template = bool(args_tuple[8]) if len(args_tuple) > 8 else False
    try:
        if fixed_template:
            (sample, tracer_bin, zrange, z_eff, param_defaults, area,
             data_release) = args_tuple[:7]
            if len(args_tuple) > 9 and args_tuple[9] != "theta":
                raise NotImplementedError("fixed_template is theta-coords only")
            # The window resolves inside the production build, as it does for
            # the labels.
            targets, diagnostics = fixed_template_fisher(
                sample, tracer_bin=tracer_bin, zrange=zrange, z_eff=z_eff,
                param_defaults=param_defaults, area=area,
                data_release=data_release)
            target_vals = [targets[t] for t in TARGET_NAMES]
            if not all(np.isfinite(v) for v in target_vals):
                return None, None, "non-finite target values"
            return args_tuple[0], target_vals, None, diagnostics
        targets = covar_task(args_tuple)
        target_vals = [targets[t] for t in TARGET_NAMES]
        if not all(np.isfinite(v) for v in target_vals):
            return None, None, "non-finite target values"
        if targets["mass_cut_at_floor"]:
            # stdout: the pool workers' stderr is discarded. The newline keeps
            # it off the generator's progress line.
            sample = args_tuple[0]
            point = ", ".join(f"{k}={float(v):.4g}" for k, v in sample.items())
            print(f"\nWARNING {args_tuple[1]}: halo mass cut at the 10^10 M_sun/h "
                  f"floor, b1 too high for this density ({point})", flush=True)
        # The fit k_max each row was built at, and whether its halo mass cut
        # sits at the grid floor, saved beside the labels.
        return args_tuple[0], target_vals, None, {
            k: targets[k] for k in ("kmax_eff", "mass_cut_at_floor")}
    except Exception:
        return None, None, traceback.format_exc()


def _worker_run_mean_targets(args_tuple):
    """Mean-pipeline worker: (cosmology, N_tracers) -> (qiso, qap, f_sigmar, m).

    z_eff is derived PER SAMPLE from the sample's N_tracers, not frozen at
    DR1's density: the FKP weight is not linear in n̄
    (`util.effective_redshift`), up to 1.22% across the emulator box on LRG3.
    It does NOT depend on the sampled cosmology -- DESI Eq. 2.1 is a
    fiducial-frame catalogue quantity.

    Freezing z_eff would also make mu and C inconsistent: the covar pipeline
    derives z_eff through the same function, so a frozen mean z_eff would put
    the mean and the covariance of the SAME per-tracer Gaussian likelihood at
    different redshifts.

    `z_eff` may be a float to pin it (--z-eff, for sensitivity checks), or
    None to derive.
    """
    (sample, tracer_bin, z_eff, param_defaults,
     area_deg2, data_release) = args_tuple
    try:
        merged_for_z = {**(param_defaults or {}), **sample}
        if z_eff is None:
            z_eff = _mean_z_eff_for_sample(
                merged_for_z, tracer_bin, area_deg2, data_release)
        extractor = _get_mean_extractor(tracer_bin, z_eff)
        merged = {**(param_defaults or {}), **sample}
        theta = sf_core._to_mean_extractor_params(merged)
        extractor(**theta)
        extractor.get()
        target_vals = [
            float(extractor.qiso),
            float(extractor.qap),
            # desilike's extractor f_sigmar uses a coefficient 10.3% high --
            # power_template.py:683 drops the log inside the tanh. A
            # no-op at dm = 0, so the fiducial null tests are unaffected.
            desi_reference.fix_desilike_fsigmar(extractor.f_sigmar,
                                                extractor.dm),
            # DESI's m (Eq. 4.9) == desilike's dm. See core.MEAN_TARGET_NAMES.
            float(extractor.dm),
        ]
        if not all(np.isfinite(v) for v in target_vals):
            return None, None, "non-finite target values"
        return sample, target_vals, None
    except Exception:
        return None, None, traceback.format_exc()


def _mean_z_eff_for_sample(sample, tracer_bin: str, area_deg2: float,
                           data_release: str = "dr1") -> float:
    """z_eff at THIS sample's N_tracers. The cosmology is built only for the
    retained "fisher_veff" convention; under "desi_eq21" (production) z_eff
    does not depend on it."""
    from desilike.theories.primordial_cosmology import get_cosmo

    cfg = sf_core.get_tracer_config(tracer_bin, analysis="shapefit",
                                    data_release=data_release)
    theta = sf_core._to_shapefit_cosmo_params(sample)
    cosmo = get_cosmo(("DESI", dict(theta)))
    try:
        return sf_core._fs_compute_z_eff(
            tracer_bin=tracer_bin, cosmo=cosmo, fo=cosmo.get_fourier(),
            area_deg2=float(area_deg2),
            b1=float(cfg.get("bias_recon", 2.0)),
            n_tracers=sample.get("N_tracers"), data_release=data_release)
    except (FileNotFoundError, ValueError):
        return float(cfg["z_eff"])


# Per-process extractor cache: construct-once/call-many (CLASS re-runs per
# call anyway, but template/fiducial assembly is not free).
#
# Now that z_eff varies per sample the key must be quantized or the cache
# never hits AND grows without bound -- the mean path already holds ~0.5 GB
# RSS per worker, so an unbounded cache of CLASS-backed extractors is an OOM.
# Rounding to 1e-4 in z is 0.01% at these redshifts, which propagates to
# ~0.002% in f_sigmar (from the measured 2.28% z -> 0.52% f_sigmar slope) --
# three orders below the emulator's own median error, so the quantization
# staircase is far too small to bias a fit. Capacity is bounded by FIFO
# eviction rather than left to grow.
_MEAN_Z_QUANTUM = 4
_MEAN_EXTRACTOR_MAXSIZE = 16
_MEAN_EXTRACTOR_CACHE: "OrderedDict[Tuple[str, float], object]" = OrderedDict()


# The mean extractor's configuration, in ONE place: `_get_mean_extractor`
# constructs from it and `mean_build_args` records it, so the regression dump
# cannot describe an extractor the labels were not made with. Why each
# value is what it is -- `with_now` pinned, `fiducial` explicit -- is in
# `_get_mean_extractor`.
_MEAN_EXTRACTOR_KWARGS = {"fiducial": "DESI", "with_now": "peakaverage"}


def mean_build_args() -> Dict[str, str]:
    """The mean arm's `build_args`: every argument the extractor resolves,
    defaults included, plus the z quantisation of its cache (z itself varies
    per sample, so it is not part of the configuration)."""
    from desilike.theories.galaxy_clustering import ShapeFitPowerSpectrumExtractor
    args = resolved_call(ShapeFitPowerSpectrumExtractor.initialize,
                         dict(_MEAN_EXTRACTOR_KWARGS))
    args["z_quantum_decimals"] = describe_value(_MEAN_Z_QUANTUM)
    return args


def _get_mean_extractor(tracer_bin: str, z_eff: float):
    key = (str(tracer_bin), round(float(z_eff), _MEAN_Z_QUANTUM))
    if key in _MEAN_EXTRACTOR_CACHE:
        _MEAN_EXTRACTOR_CACHE.move_to_end(key)
    else:
        from desilike.theories.galaxy_clustering import ShapeFitPowerSpectrumExtractor

        # with_now MUST be explicit — same de-wiggling trap as the template.
        # It is set to 'peakaverage', which happens to equal desilike's default;
        # pinning it is still the point, so an upstream default change cannot
        # silently redefine the labels.
        #
        # 'peakaverage' and not 'wallish2018', for two reasons:
        #   - it is what DESI's compressed likelihood uses (desilike at
        #     7d51f4f8: PowerSpectrumBAOFilter(..., engine='peakaverage'));
        #   - the covar path resolves to peakaverage no matter what it is
        #     handed, because REPT overrides it (core.py). Putting the mean
        #     path on wallish2018 would make the two halves of this pipeline
        #     disagree with each other AND with DESI.
        # The difference from wallish2018: +0.004 in dm (0.02-0.08 sigma) and
        # +0.36% in f_sigmar, at DESI's MAP.
        #
        # `fiducial` is explicit for the same reason, even though 'DESI' is
        # already desilike's default. It is the denominator of every mean
        # label: BAOExtractor._set_base(fiducial=True) evaluates it once at
        # init, and get() returns qiso = DV_over_rd / DV_over_rd_fid,
        # qap = DH_over_DM / DH_over_DM_fid. An upstream default change would
        # silently redefine the whole training set, exactly as the
        # 'peakaverage' default silently mislabelled sigma ~2x.
        #
        # NOTE this is the plain DESI fiducial, NOT the ("DESI", theta_cosmo)
        # the covar template uses (core.py). There the fiducial IS the sample,
        # so q == 1 identically and only the Fisher curvature is meaningful;
        # here the fiducial is fixed and q carries the AP signal.
        extractor = ShapeFitPowerSpectrumExtractor(
            z=float(key[1]), **_MEAN_EXTRACTOR_KWARGS)
        _MEAN_EXTRACTOR_CACHE[key] = extractor
        while len(_MEAN_EXTRACTOR_CACHE) > _MEAN_EXTRACTOR_MAXSIZE:
            _MEAN_EXTRACTOR_CACHE.popitem(last=False)
    return _MEAN_EXTRACTOR_CACHE[key]
