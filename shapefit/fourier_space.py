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

import sys
import traceback
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from desilike import Fisher

from desilike_emulator.shapefit import desi_reference
from util import describe_value, resolved_call

# Robust import of the sibling core module (never a bare `import core`, which
# is ambiguous once both bao/ and shapefit/ have been put on sys.path).
try:
    from desilike_emulator.shapefit import core as sf_core
except (ImportError, ModuleNotFoundError):
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "shapefit_core", str(Path(__file__).resolve().parent / "core.py")
    )
    sf_core = importlib.util.module_from_spec(_spec)
    sys.modules["shapefit_core"] = sf_core
    _spec.loader.exec_module(sf_core)

TARGET_NAMES = sf_core.TARGET_NAMES
_PHYS_NAMES = sf_core._PHYS_NAMES

# Internal desilike parameter names of the ShapeFit block (template basis).
_SF_INTERNAL = ["qiso", "qap", "df", "dm"]

# Builder arguments that vary along the design grid by construction, so they
# describe a SAMPLE, not the build. Excluded from `build_args`.
_PER_SAMPLE_ARGS = ("N_tracers", "theta_cosmo")


# ===========================================================================
# Fisher reduction (copied from bao/fourier_space.py -- small, pure-numpy,
# already generic in the kept-parameter name list; unlike bao's copy it refuses
# a Fisher that is not positive definite, S167)
# ===========================================================================
class NonPositiveFisher(ValueError):
    """The Fisher matrix has an eigenvalue <= 0, so it is not a Fisher matrix.

    Raised rather than patched (shapefit/S167). The generator counts it as a
    failed sample and draws a replacement, as it does for the Omega_m cut."""


# Smallest eigenvalue a Fisher matrix may have, relative to its largest (S167).
_MIN_EIG_RATIO = 1e-12


def _positive_definite_fisher(F_matrix: np.ndarray) -> np.ndarray:
    """The symmetrized Fisher matrix, or `NonPositiveFisher` if it is not
    positive definite.

    This used to add a diagonal jitter of |min eigenvalue| and carry on. On the
    v4 labels that jitter fired on 1.3% of LRG2 (0.05-0.32% of BGS, LRG1, LRG3),
    and the label came out as sigma ~ 1e4 with every rho at +-1 -- numerical
    noise, not a forecast, and not even reproducible. The Fisher is J^T P J, so
    it goes negative only through the data covariance: at high growth rate the
    REPT model's P(k,mu) turns negative along the line of sight inside the fit
    range, and the Gaussian covariance built from it sometimes stops being
    positive definite (S167). This catches only those samples; most samples
    with a negative model still pass, as ordinary-looking labels (S167).

    "Positive" means above `_MIN_EIG_RATIO` of the largest eigenvalue, not
    merely above zero: an eigenvalue that is zero in exact arithmetic comes back
    from `eigvalsh` as +-1e-17, and the Cholesky solve would turn a +1e-17 into
    the same enormous sigma. Healthy label matrices sit at condition numbers of
    4e8-2e9, so the 1e12 cut leaves a 500x margin."""
    F_matrix = np.asarray(F_matrix, dtype=np.float64)
    F_matrix = 0.5 * (F_matrix + F_matrix.T)
    eig = np.linalg.eigvalsh(F_matrix)
    if not eig[0] > _MIN_EIG_RATIO * eig[-1]:
        raise NonPositiveFisher(
            f"Fisher matrix is not positive definite (min eigenvalue {eig[0]:.3e}, "
            f"max {eig[-1]:.3e})")
    return F_matrix


def _cov_keep_from_fisher_matrix(
    F_matrix: np.ndarray,
    all_names: List[str],
    keep_names: List[str],
) -> np.ndarray:
    """Marginalized covariance of ``keep_names`` from a full Fisher matrix
    (Cholesky Schur solve; marginalizes every other parameter in the slice).
    Raises `NonPositiveFisher` for a matrix that is not positive definite."""
    F_matrix = _positive_definite_fisher(F_matrix)
    keep_idx = [all_names.index(p) for p in keep_names]

    E = np.zeros((F_matrix.shape[0], len(keep_idx)))
    for j, idx in enumerate(keep_idx):
        E[idx, j] = 1.0

    c, low = cho_factor(F_matrix, check_finite=False)
    cov_subset = cho_solve((c, low), E, check_finite=False)
    cov_keep = cov_subset[np.ix_(keep_idx, range(len(keep_idx)))]

    cov_keep = 0.5 * (cov_keep + cov_keep.T)
    return cov_keep


def _sf_fisher_reduction(info: Dict, return_full: bool = False):
    """Fisher for one likelihood -> marginalized 4x4 covariance in the
    PHYSICAL basis (qiso, qap, f_sigmar, m).

    desilike's ShapeFit template varies (qiso, qap, df, dm) internally. `df` is
    a free multiplier on f, and Eq. (4.9)'s tilt vanishes at the pivot, so
    `df * f_sigmar_fid` alone is m-INDEPENDENT. DESI's published f sigma_s8 is
    not: Eq. (4.10) gives `d ln(f sigma_s8)/dm = 0.75577`, and Table 9's caption
    confirms the published values carry it. So

        f_sigmar = f_sigmar_fid * df * exp(c * dm),   c = _SF_DM_COEFF
        m        = m_fid + dm                          (unit Jacobian)

    and the Jacobian is SHEARED, not diagonal:

        J = [[1, 0,            0,               0],
             [0, 1,            0,               0],
             [0, 0, f_sigmar_fid, c*f_sigmar_fid],
             [0, 0,            0,               1]]

    Linearised at the fiducial, the same Gaussian approximation DESI apply in
    Appendix A. Before S126d this was `diag(1, 1, f_sigmar_fid, 1)`, which put
    the covar labels in a different convention from the MEAN labels (which come
    from desilike's extractor and always carried the m-dependence) and from
    DESI. S126b measured the cost: rho(f_sigmar,m) came out sign-flipped against
    DESI on five of six tracers, and the fix takes mean |drho| over the chains
    from 0.1466 to 0.0918.

    With ``return_full``, also returns (F_full, all_names) -- the Fisher over
    EVERY varied parameter, nuisances included. The MCMC needs that to shape
    its walker ball (S117): the 4x4 reduction has already marginalized away
    the nuisance directions that the sampler actually has to explore.
    """
    likelihood = info["likelihood"]
    params = info["params"]

    fisher = Fisher(likelihood)
    fisher_result = fisher(**params)

    F_full = -np.array(fisher_result._hessian)
    all_names = [str(p) for p in fisher_result.names()]
    missing = [p for p in _SF_INTERNAL if p not in all_names]
    if missing:
        raise ValueError(
            f"ShapeFit params {missing} not in Fisher slice {all_names}"
        )

    cov_sf = _cov_keep_from_fisher_matrix(F_full, all_names, _SF_INTERNAL)

    # The Jacobian is evaluated AT `params`. For the labels that point is the
    # template's own fiducial (df = 1, dm = 0) and the two lines below reduce to
    # the previous constants; the fixed-template analysis (S161) reduces its
    # Fisher at a best fit that is nowhere near it, and there
    # d(f_sigmar)/d(df) = f_sigmar_fid e^{c dm} and
    # d(f_sigmar)/d(dm) = c f_sigmar_fid df e^{c dm}.
    f_sigmar_fid = float(info["f_sigmar_fid"])
    c = desi_reference._SF_DM_COEFF
    df_at = float(params.get("df", 1.0))
    dm_at = float(params.get("dm", 0.0))
    J = np.diag([1.0, 1.0, f_sigmar_fid * np.exp(c * dm_at), 1.0])
    J[2, 3] = c * f_sigmar_fid * df_at * np.exp(c * dm_at)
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
# Fixed-DESI-fiducial-template analysis (S161; bao/§127 is the BAO original)
# ===========================================================================
# The template fiducial's Cosmology, one instance per process so its CLASS run
# is paid once (S160's lesson: a ("DESI", theta) tuple re-runs CLASS).
_FID_STATE: Dict[str, object] = {}

# Exactly linear in the model, verified to 5e-13 by a three-point test on every
# one of them (test_fixed_fiducial_template.py). They are marginalized in closed
# form rather than fitted: with a Gaussian prior N(0, s^2) on a linear direction
# B, marginalizing is C -> C + B diag(s^2) B^T, which is exact and costs one
# model evaluation per parameter instead of a fit dimension each.
# b2p and bsp are NOT linear (ratio ~2) and are fitted.
_LINEAR_NUISANCES = ("alpha0p", "alpha2p", "alpha4p", "sn0p", "sn2p", "sn4p")


def _fid_cosmology() -> Dict:
    if "cosmo" not in _FID_STATE:
        from desilike.theories.primordial_cosmology import get_cosmo
        theta = sf_core._to_shapefit_cosmo_params(
            {**sf_core.PARAM_DEFAULTS, **sf_core.FIDUCIAL_SAMPLE})
        _FID_STATE.update(theta=theta, cosmo=get_cosmo(("DESI", dict(theta))))
    return _FID_STATE


def _ap_remap(cosmo_t, cosmo_f, z: float) -> Dict[str, float]:
    """desilike's (qiso, qap) for coordinates assumed fiducial, universe θ.

    `APEffect` builds qpar = DH/DH_fid and qper = DM/DM_fid in Mpc/h (h cancels
    in both ratios), then qiso = qpar^(1/3) qper^(2/3), qap = qpar/qper. This is
    the GEOMETRIC remap, with no r_d in it: it is what puts θ's own model on
    DESI-fiducial coordinates. The compressed q's the fit should RECOVER are
    r_d-normalized, and `_truth_compressed` takes those from the extractor.
    """
    qpar = float(cosmo_f.efunc(z) / cosmo_t.efunc(z))
    qper = float(cosmo_t.comoving_angular_distance(z)
                 / cosmo_f.comoving_angular_distance(z))
    return {"qiso": qpar ** (1.0 / 3.0) * qper ** (2.0 / 3.0), "qap": qpar / qper}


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

    The Fourier counterpart of bao/§127, in the compressed basis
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
    reading the σ (bao/§127 found the same, which is why the labels keep the
    template at θ).
    """
    from scipy.optimize import least_squares
    import util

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
    # labels (S162), so the configuration -- windowed covariance AND the window on the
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
    # on it (the trap bao/§127 records).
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
    cov_phys = _sf_fisher_reduction({"likelihood": like, "params": best,
                                     "f_sigmar_fid": info_f["f_sigmar_fid"]})
    targets = dict(zip(TARGET_NAMES, fisher_cov_to_emulator_targets(cov_phys)))
    f_sigmar_best = (float(info_f["f_sigmar_fid"]) * best["df"]
                     * float(np.exp(c_dm * best["dm"])))
    m_best = float(best["dm"])
    targets.update(z_eff=float(z_eff), f_sigmar_fid=float(info_f["f_sigmar_fid"]),
                   m_fid=float(info_f["m_fid"]), template="desi_fiducial")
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
                           float_sigma_damp=True, **kwargs):
    """`build_shapefit_likelihood` for one SAMPLE, in the labels' own configuration.

    The single build behind every label: `run_fisher` calls it, and so does the
    regression harness. `build_shapefit_likelihood` itself takes theta_cosmo and
    allows the mixed window cells -- S149's crossing is built out of them -- so
    every caller that re-specified the conversion and the configuration was a place the
    labels could drift away from (S162, and bao/§123 before it).

    `windowed_cov=True` with `wmatrix=None` resolves the window here rather than
    raising: that pairing is the ONLY one the labels have been validated in
    (S151), so a caller asking for the label cell should get it.
    """
    if windowed_cov and wmatrix is None:
        from desilike_emulator.shapefit import window_matrix as _wmx
        wmatrix = _wmx.fit_wmatrix(tracer_bin)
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
    # this instead of describing the configuration in words (S164).
    info["build_args"] = resolved_call(sf_core.build_shapefit_likelihood, call,
                                       exclude=_PER_SAMPLE_ARGS)
    return info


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
) -> Dict[str, float]:
    """Convert a sample dict (N_tracers + cosmo params) to the 10 emulator
    targets, plus bookkeeping extras (z_eff, f_sigmar_fid, m_fid).

    `windowed_cov` swaps the unwindowed Gaussian for the thecov survey-kernel
    construction and drops the SSC term (S108-S115). The kernels are frame-fixed
    at N=1.0 per tracer, so they are loaded once per worker process and cached;
    only the P contraction is redone per sample. S107 measured the frame-fixing
    approximation at 2.96% at the design-box edge in N_tracers.

    Defaults to the production cell: `windowed_cov=True`, with the matching
    `wmatrix` resolved per tracer when none is passed, so the theory is
    convolved by the same survey window the covariance describes. Both halves
    or neither -- S149's crossing puts the covariance-only cell at D_J 1.572,
    against 1.448 for no window at all and 0.828 for both, and the labels have
    only ever been checked in the both-on cell. `windowed_cov=False` (and no
    `wmatrix`) gives the unwindowed Gaussian + SSC arm."""
    if param_defaults:
        sample = {**param_defaults, **sample}

    N_tracers = float(sample["N_tracers"])
    theta_cosmo = sf_core._to_shapefit_cosmo_params(sample)

    kwargs = {}
    if theory_cls is not None:
        kwargs["theory_cls"] = theory_cls
    if theory_kwargs is not None:
        kwargs["theory_kwargs"] = theory_kwargs

    # Defaults to the PRODUCTION cell (S162): `windowed_cov=True` with no
    # `wmatrix` resolves this tracer's window inside `build_prod_likelihood`.
    # It defaulted to unwindowed, and the labels were right only because the
    # worker passed both explicitly -- every other caller (validate_forecast's
    # checks, plot_ntracers_dependence) silently got the cell the labels left
    # at S151. The one mixed pairing still reachable is a window beside an
    # UNWINDOWED covariance, and this path emits labels, so it refuses it.
    if wmatrix is not None and not windowed_cov:
        raise ValueError(
            "wmatrix without windowed_cov pairs convolved derivatives with an "
            "UNWINDOWED covariance -- S149's conv_only corner, not the production cell. "
            "Pass windowed_cov=True (the default), or drop wmatrix for the "
            "unwindowed arm.")

    info = build_prod_likelihood(
        sample, tracer_bin=tracer_bin, windowed_cov=windowed_cov,
        wmatrix=wmatrix, zrange=zrange, z_eff=z_eff, area=area,
        data_release=data_release, resolution=resolution,
        float_sigma_damp=float_sigma_damp, **kwargs,
    )

    cov_phys = _sf_fisher_reduction(info)
    target_vals = fisher_cov_to_emulator_targets(cov_phys)

    out = dict(zip(TARGET_NAMES, target_vals))
    out["z_eff"] = float(info["z_eff"])
    out["f_sigmar_fid"] = float(info["f_sigmar_fid"])
    out["m_fid"] = float(info["m_fid"])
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
    # 8th element is `windowed_cov` (S108-S115), unpacked with a default so a
    # 7-element tuple from an older caller still works rather than raising in a
    # spawn worker, where the traceback is easy to lose.
    windowed_cov = bool(args_tuple[7]) if len(args_tuple) > 7 else False
    # N_tracers reaches the frozen kernels through this call: `core` passes
    # `n_factor=bao_core._nz_scale_factor(...)` into `windowed_gaussian_cov`,
    # which applies the S122 block rescale (terms 9-13 x r, 14 x r^2). The
    # density axis comes with the windowing, not separately. The COSMOLOGY axis
    # does not: the kernels stay frozen at the fiducial (S145a/S145c, both
    # tiers gated off), which is a known and measured bias in the labels.
    return run_fisher(
        sample, tracer_bin=tracer_bin, zrange=zrange, z_eff=z_eff,
        param_defaults=param_defaults, area=area, data_release=data_release,
        windowed_cov=windowed_cov,
    )


def _worker_run_fisher_targets(args_tuple):
    """Covar worker: `covar_task` projected onto the emulator targets, or the
    fixed-template analysis when the 9th element asks for it (S161).

    The task tuple carries `data_release` (as the mean worker's always has):
    without it this fell back to run_fisher's data_release="dr1" default, so a
    dr2 run would have been saved under dr2/ while being generated from dr1
    n(z) slices and the dr1 z_eff."""
    fixed_template = bool(args_tuple[8]) if len(args_tuple) > 8 else False
    try:
        if fixed_template:
            (sample, tracer_bin, zrange, z_eff, param_defaults, area,
             data_release) = args_tuple[:7]
            # The window resolves inside the production build, as it does for
            # the labels; `--fixed-template` requires `--windowed` (_backend).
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
        return args_tuple[0], target_vals, None
    except Exception:
        return None, None, traceback.format_exc()


def _worker_run_mean_targets(args_tuple):
    """Mean-pipeline worker: (cosmology, N_tracers) -> (qiso, qap, f_sigmar, m).

    z_eff is derived PER SAMPLE from the sample's N_tracers, not frozen at
    DR1's density: the FKP weight is not linear in n̄
    (`util.effective_redshift`), up to 1.22% across the emulator box on LRG3.
    It does NOT depend on the sampled cosmology -- DESI Eq. 2.1 is a
    fiducial-frame catalogue quantity (S159, which supersedes the
    cosmology dependence S42 described here).

    Freezing z_eff also made mu and C inconsistent: the covar pipeline derives
    z_eff through the same function, so a frozen mean z_eff put the mean and
    the covariance of the SAME per-tracer Gaussian likelihood at different
    redshifts. See shapefit CHANGELOG S42.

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
            # power_template.py:683 drops the log inside the tanh (S126c). A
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
    does not depend on it (S159)."""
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
# cannot describe an extractor the labels were not made with (S164). Why each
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
        # 'peakaverage' and not 'wallish2018' since S76, for two reasons:
        #   - it is what DESI's compressed likelihood uses (S73, read at
        #     7d51f4f8: PowerSpectrumBAOFilter(..., engine='peakaverage'));
        #   - the covar path resolves to peakaverage no matter what it is
        #     handed, because REPT overrides it (core.py, S76). Leaving the
        #     mean path on wallish2018 would make the two halves of this
        #     pipeline disagree with each other AND with DESI.
        # Cost of the switch, measured in S74: +0.004 in dm (0.02-0.08 sigma)
        # and +0.36% in f_sigmar, at DESI's MAP.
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
