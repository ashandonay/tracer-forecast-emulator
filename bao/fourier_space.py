"""Fourier-space BAO Fisher backend.

Single-bin Fisher forecast in P(k)-space with the analytic Gaussian (FKP +
SSC + recon-shot) covariance built by ``core.build_bao_likelihood``. This
module owns the Fourier-specific parts: the q-parameter Fisher reduction, the
σ-mapping, the multiprocessing workers, and the legacy cov-triplet CLI.

Sparse tracers (``_ISO_TRACERS`` = BGS, QSO) use an isotropic monopole-only qiso
fit; all other tracers use the anisotropic qpar/qper fit (see
get_bao_fisher_covariance). The shared BAO modelling, cosmology mapping, sampling
and generate_dataset engine live in core; the config-space counterpart is
config_space.py.

Entry points
------------
* run_fisher(sample, ...)                  → cov triplet + fiducial D/rd
* _worker_run_fisher / _worker_run_fisher_sigma : picklable Pool workers
* fisher_sigma_task : the label worker's Fisher, raw (closure test entry point)
* main()                                   → legacy cov-triplet training-data CLI
  (the σ-triplet unified CLI is generate_covar_data.py)
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import sys
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from desilike import Fisher
from desilike.theories.galaxy_clustering import BAOPowerSpectrumTemplate

from desilike_emulator.bao import core
from desilike_emulator.bao.core import (
    COSMO_MODELS,
    CONSTRAINTS,
    DEFAULT_PRIORS,
    PARAM_DEFAULTS,
    _ISO_TRACERS,
    _load_nz_slices,
    _to_bao_cosmo_params,
    build_bao_likelihood,
    generate_dataset,
)
from util import (
    TRACER_TYPE_CHOICES,
    get_default_save_path,
    get_tracer_config,
    ntracers_range,
    parse_priors,
    save_dataset,
    tracer_area,
)

# Fourier cov-triplet target: upper triangle of the 2x2 (DH/rd, DM/rd) covariance.
_PHYS_NAMES = ["DH_over_rd", "DM_over_rd"]
_TRIU_I, _TRIU_J = np.triu_indices(2)
TARGET_NAMES = [f"cov_{_PHYS_NAMES[i]}_{_PHYS_NAMES[j]}" for i, j in zip(_TRIU_I, _TRIU_J)]

# Unified distance-error target (shared with config_space); defined in core.
SIGMA_TARGET_NAMES = core.SIGMA_TARGET_NAMES


# ===========================================================================
# q-parameter Fisher reduction
# ===========================================================================
def _regularize_fisher_matrix(F_matrix: np.ndarray) -> np.ndarray:
    """Symmetrize and add tiny diagonal jitter if needed."""
    F_matrix = np.asarray(F_matrix, dtype=np.float64)
    F_matrix = 0.5 * (F_matrix + F_matrix.T)

    eigvals = np.linalg.eigvalsh(F_matrix)
    min_eig = float(eigvals.min())
    if min_eig <= 0:
        diag_scale = float(np.mean(np.diag(F_matrix)))
        jitter = max(abs(min_eig), 1e-12 * abs(diag_scale), 1e-30)
        F_matrix = F_matrix + np.eye(F_matrix.shape[0]) * jitter

    return F_matrix


def _cov_q_from_fisher_matrix(
    F_matrix: np.ndarray,
    all_names: list[str],
    bao_internal: list[str] | None = None,
) -> np.ndarray:
    """
    Return the marginalized covariance of qpar/qper from a full Fisher matrix.

    This marginalizes over all nuisance parameters in the slice.
    """
    if bao_internal is None:
        bao_internal = ["qpar", "qper"]

    F_matrix = _regularize_fisher_matrix(F_matrix)
    bao_idx = [all_names.index(p) for p in bao_internal]

    E = np.zeros((F_matrix.shape[0], len(bao_idx)))
    for j, idx in enumerate(bao_idx):
        E[idx, j] = 1.0

    try:
        c, low = cho_factor(F_matrix, check_finite=False)
        cov_subset = cho_solve((c, low), E, check_finite=False)
        cov_q = cov_subset[np.ix_(bao_idx, range(len(bao_idx)))]
    except np.linalg.LinAlgError:
        cov_full = np.linalg.pinv(F_matrix, rcond=1e-12)
        cov_q = cov_full[np.ix_(bao_idx, bao_idx)]

    cov_q = 0.5 * (cov_q + cov_q.T)
    return cov_q


def _q_fisher_from_bao_likelihood_info(info: Dict) -> np.ndarray:
    """
    Build Fisher for one likelihood and return marginalized 2x2 Fisher
    information on qpar/qper.
    """
    likelihood = info["likelihood"]
    params = info["params"]

    fisher = Fisher(likelihood)
    fisher_result = fisher(**params)

    F_full = -np.array(fisher_result._hessian)
    all_names = [str(p) for p in fisher_result.names()]

    # Isotropic fit exposes a single qiso dilation; anisotropic fits qpar/qper.
    bao_internal = ["qiso"] if "qiso" in all_names else ["qpar", "qper"]
    cov_q = _cov_q_from_fisher_matrix(F_full, all_names, bao_internal=bao_internal)

    # Convert marginalized covariance back to marginalized information.
    # This is equivalent to the Schur-complement Fisher on qpar/qper.
    try:
        F_q = np.linalg.inv(cov_q)
    except np.linalg.LinAlgError:
        F_q = np.linalg.pinv(cov_q, rcond=1e-12)

    F_q = 0.5 * (F_q + F_q.T)
    return F_q


def _resolve_area(area, tracer_bin: str, data_release: str = "dr1") -> float:
    """Per-tracer effective footprint in deg^2; `area=None` means "look it up".

    The default used to be a hard-coded 14000.0 -- not any DESI number, and
    ~2.4x the LRG footprint (DESI 2024 II Table 2: BGS 7473, LRG 5740, ELG 5924,
    QSO 7249). S53/S55 routed the per-tracer areas into `config_space` (e77905b)
    and stopped there, so this path kept a uniform area while config did not.

    That asymmetry was INVISIBLE until S85-S91: with n-bar = N*frac/V the area
    cancels in the FKP integrals (n^a scales as V^-a and the weight carries V^a),
    so both frames agreed to ~1-2% by construction. Once the covariance density
    moved onto DESI's NX -- fixed, and area-independent -- the cancellation
    stopped and the two frames split by 12-13% at the fiducial on every
    anisotropic tracer, with only the footprint responsible (the pivot accounts
    for <=0.3%). Measured 2026-08-25; see `regress_sigmas.compare_frames`.

    Explicit `area` is still honoured, for the diagnostics that deliberately
    sweep it. Passing None is what production should do."""
    if area is None:
        return float(tracer_area(tracer_bin, data_release))
    return float(area)


# ===========================================================================
# Covariance → distance errors
# ===========================================================================
def get_bao_fisher_covariance(
    N_tracers: float,
    theta_cosmo: Dict[str, float],
    hrdrag: float,
    tracer_bin: str = "LRG2",
    zrange: Tuple[float, float] | None = None,
    z_eff: float | None = None,
    area: float | None = None,
    resolution: int = 3,
    tracer_config: Dict[str, float] | None = None,
    override_sigmas: Tuple[float, float] | None = None,
    n_iter: int = 1,
    include_fog: bool = True,
    float_sigma_bao: bool = True,
    kmax_cov: float | None = None,
    data_release: str = "dr1",
    wmatrix=None,
    windowed_cov: bool = False,
    kernel_kmin: float = 0.01,
) -> Dict[str, float]:
    """Compute the 2x2 BAO covariance matrix from a single-bin Fisher forecast.

    Isotropic tracer bins (data_release-dependent; see core.is_iso_tracer_bin) use a
    qiso fit; all others use qpar/qper.
    """
    area = _resolve_area(area, tracer_bin, data_release)
    apmode = "qiso" if core.is_iso_tracer_bin(tracer_bin, data_release) else "qparqper"
    # Through the production build: the same assembly of the builder call --
    # window, kmax, apmode, recorded build_args -- that `build_prod_likelihood`
    # and so the regression harness use (bao/§129). Until then this made its own
    # `build_bao_likelihood` call and the harness a parallel one, identical only
    # while the defaults they each left out happened to agree.
    info = _build_prod_info(
        N_tracers=N_tracers, theta_cosmo=theta_cosmo, hrdrag=hrdrag,
        tracer_bin=tracer_bin, zrange=zrange, z_eff=z_eff, area=area,
        # Forward the data_release: it is the reference count z_eff's N-scaling is
        # measured against (core._nz_scale_factor), so a dr2 caller resolving
        # against dr1 would silently mis-scale n(z).
        data_release=data_release,
        # The window travels with the forecast or not at all. core.py refuses
        # the half-set combinations (S127g).
        windowed_cov=windowed_cov, wmatrix=wmatrix, kmax_cov=kmax_cov,
        resolution=resolution, tracer_config=tracer_config,
        override_sigmas=override_sigmas, n_iter=n_iter, include_fog=include_fog,
        float_sigma_bao=float_sigma_bao, kernel_kmin=kernel_kmin,
    )

    F_q = _q_fisher_from_bao_likelihood_info(info)

    try:
        cov_q = np.linalg.inv(F_q)
    except np.linalg.LinAlgError:
        cov_q = np.linalg.pinv(F_q, rcond=1e-12)

    template = info["template"]

    # Use template.{DH,DM}_over_rd_fid directly — dimensionally correct.
    # The naive `template.DH_fid / info["rd"]` form is dimensionally mixed
    # (DH_fid is Mpc/h, info["rd"] is proper Mpc) and underreports σ by 1/h.
    # S103: hrdrag must set r_d; see core.fid_over_rd.
    DH_over_rd_fid, DM_over_rd_fid, _DV_over_rd_fid = core.fid_over_rd(
        template, info["rd"] * core._H_FID)

    if apmode == "qiso":
        # qiso scales DH and DM by the same dilation, so J = [DH_fid; DM_fid] and
        # cov_phys = J·Var(qiso)·Jᵀ is rank-1 (fully correlated). _cov_to_sigma_triplet
        # then gives σ(DV/rd) = √Var(qiso)·(DV/rd)_fid — the direct isotropic error.
        J = np.array([[DH_over_rd_fid], [DM_over_rd_fid]])
    else:
        J = np.diag([DH_over_rd_fid, DM_over_rd_fid])
    cov_phys = J @ cov_q @ J.T

    upper_tri_vals = cov_phys[_TRIU_I, _TRIU_J]
    out = dict(zip(TARGET_NAMES, upper_tri_vals))
    # Fiducial D/rd values: needed to convert the covariance to the unified
    # distance-error triplet (σ_DV/rd uses the AP combination — see
    # _cov_to_sigma_triplet). Extra keys; legacy callers read only TARGET_NAMES.
    out["DH_over_rd_fid"] = DH_over_rd_fid
    out["DM_over_rd_fid"] = DM_over_rd_fid
    out["DV_over_rd_fid"] = _DV_over_rd_fid
    return out


def get_bao_fisher_covariance_sliced_nz(
    N_tracers: float,
    theta_cosmo: Dict[str, float],
    hrdrag: float,
    nz_slices_path: str | Path,
    tracer_bin: str = "LRG2",
    z_eff_bin: float | None = None,
    area: float | None = None,
    resolution: int = 3,
    tracer_config: Dict[str, float] | None = None,
    override_sigmas: Tuple[float, float] | None = None,
    n_iter: int = 1,
    include_fog: bool = True,
    float_sigma_bao: bool = True,
    data_release: str = "dr1",
) -> Dict[str, float]:
    """
    Compute BAO covariance using redshift-sliced n(z).

    The CSV supplies slice_fraction, zlow, zhigh, zmid. For a sampled total
    N_tracers, each slice gets N_i = N_tracers * slice_fraction_i.

    We marginalize each slice over its own nuisance parameters and sum only
    the BAO (qpar/qper, or qiso for isotropic tracers) Fisher information.
    """
    area = _resolve_area(area, tracer_bin, data_release)
    slices = _load_nz_slices(nz_slices_path)

    cfg = get_tracer_config(tracer_bin, data_release=data_release)
    if z_eff_bin is None:
        z_eff_bin = float(cfg["z_eff"])

    apmode = "qiso" if core.is_iso_tracer_bin(tracer_bin, data_release) else "qparqper"
    n_q = 1 if apmode == "qiso" else 2
    F_q_total = np.zeros((n_q, n_q), dtype=np.float64)

    for _, row in slices.iterrows():
        frac = float(row["slice_fraction"])
        if frac <= 0.0:
            continue

        N_i = float(N_tracers) * frac
        zlo_i = float(row["zlow"])
        zhi_i = float(row["zhigh"])
        zmid_i = float(row["zmid"])

        # Skip vanishingly tiny slices.
        if N_i <= 0.0 or zhi_i <= zlo_i:
            continue

        info_i = build_bao_likelihood(
            N_tracers=N_i,
            theta_cosmo=theta_cosmo,
            hrdrag=hrdrag,
            tracer_bin=tracer_bin,
            zrange=(zlo_i, zhi_i),
            z_eff=zmid_i,
            area=area,
            resolution=resolution,
            tracer_config=tracer_config,
            override_sigmas=override_sigmas,
            n_iter=n_iter,
            include_fog=include_fog,
            float_sigma_bao=float_sigma_bao,
            apmode=apmode,
        )

        F_q_total += _q_fisher_from_bao_likelihood_info(info_i)

    F_q_total = _regularize_fisher_matrix(F_q_total)

    try:
        cov_q = np.linalg.inv(F_q_total)
    except np.linalg.LinAlgError:
        cov_q = np.linalg.pinv(F_q_total, rcond=1e-12)

    # Convert qpar/qper to DH/rd and DM/rd at the bin-level effective redshift.
    # The slices are used to compute total information, but the target remains
    # the published/bin-level BAO distance at z_eff_bin.
    template_bin = BAOPowerSpectrumTemplate(
        z=z_eff_bin,
        fiducial=("DESI", dict(theta_cosmo)),
        apmode=apmode,
    )

    # Use template_bin.{DH,DM}_over_rd_fid directly — dimensionally correct.
    # The naive `template_bin.DH_fid / rd` form is dimensionally mixed
    # (DH_fid is Mpc/h, rd here is proper Mpc) and underreports σ by 1/h.
    # S103: hrdrag must set r_d; see core.fid_over_rd.
    DH_over_rd_fid, DM_over_rd_fid, _DV_over_rd_fid = core.fid_over_rd(
        template_bin, info["rd"] * core._H_FID)

    # qiso → rank-1 (DH/rd, DM/rd) cov (see get_bao_fisher_covariance).
    if apmode == "qiso":
        J = np.array([[DH_over_rd_fid], [DM_over_rd_fid]])
    else:
        J = np.diag([DH_over_rd_fid, DM_over_rd_fid])
    cov_phys = J @ cov_q @ J.T

    upper_tri_vals = cov_phys[_TRIU_I, _TRIU_J]
    out = dict(zip(TARGET_NAMES, upper_tri_vals))
    out["DH_over_rd_fid"] = DH_over_rd_fid
    out["DM_over_rd_fid"] = DM_over_rd_fid
    out["DV_over_rd_fid"] = _DV_over_rd_fid
    return out


def run_fisher(
    sample: Dict[str, float],
    tracer_bin: str = "LRG2",
    zrange: Tuple[float, float] | None = None,
    z_eff: float | None = None,
    param_defaults: Dict[str, float] | None = None,
    area: float | None = None,
    override_sigmas: Tuple[float, float] | None = None,
    n_iter: int = 1,
    include_fog: bool = True,
    float_sigma_bao: bool = True,
    nz_slices_path: str | Path | None = None,
    kmax_cov: float | None = None,
    data_release: str = "dr1",
    wmatrix=None,
    windowed_cov: bool = True,
    kernel_kmin: float = 0.01,
) -> Dict[str, float]:
    """Convert a sample dict (with N_tracers + cosmo params) to Fisher covariance elements.

    Defaults to the production cell, as shapefit's `run_fisher` does (S162 there,
    §129 here): `windowed_cov=True`, with the label worker's window resolved when
    none is passed, at `core.LABEL_KMAX_COV` when `kmax_cov` is None. It
    defaulted to unwindowed; the labels were right only because the worker
    passed both halves. Callers that WANT the unwindowed arm -- the eval
    quantity `covar`, the legacy 2x2 worker, the sliced-n(z) path -- say so with
    `windowed_cov=False`.
    """
    if param_defaults:
        sample = {**param_defaults, **sample}

    N_tracers = sample["N_tracers"]
    theta_cosmo, hrdrag = _to_bao_cosmo_params(sample)
    area = _resolve_area(area, tracer_bin, data_release)

    if nz_slices_path is not None:
        if windowed_cov or wmatrix is not None:
            raise NotImplementedError(
                "the sliced-n(z) path has no windowing support; passing "
                "wmatrix/windowed_cov here would silently return an "
                "UNWINDOWED forecast under a windowed-looking call.")
        return get_bao_fisher_covariance_sliced_nz(
            N_tracers=N_tracers,
            theta_cosmo=theta_cosmo,
            hrdrag=hrdrag,
            nz_slices_path=nz_slices_path,
            tracer_bin=tracer_bin,
            z_eff_bin=z_eff,
            area=area,
            override_sigmas=override_sigmas,
            n_iter=n_iter,
            include_fog=include_fog,
            float_sigma_bao=float_sigma_bao,
            data_release=data_release,
        )

    return get_bao_fisher_covariance(
        N_tracers=N_tracers,
        theta_cosmo=theta_cosmo,
        hrdrag=hrdrag,
        tracer_bin=tracer_bin,
        zrange=zrange,
        z_eff=z_eff,
        area=area,
        override_sigmas=override_sigmas,
        n_iter=n_iter,
        include_fog=include_fog,
        float_sigma_bao=float_sigma_bao,
        kmax_cov=kmax_cov,
        data_release=data_release,
        wmatrix=wmatrix,
        windowed_cov=windowed_cov,
        kernel_kmin=kernel_kmin,
    )


# The DESI-fiducial Cosmology for the fixed template, one instance per process so its
# CLASS run is paid once (bao/§127).
_FID_COSMO: Dict[str, object] = {}


def _fid_cosmology():
    if "cosmo" not in _FID_COSMO:
        from desilike_emulator.bao.config_space import _FID
        theta_fid, hrdrag_fid = _to_bao_cosmo_params({**core.PARAM_DEFAULTS, **_FID})
        _FID_COSMO.update(theta=theta_fid, hrdrag=hrdrag_fid,
                          cosmo=core.get_cosmo(("DESI", dict(theta_fid))))
    return _FID_COSMO


def fixed_template_fisher(sample, tracer_bin="LRG2", zrange=None, z_eff=None, area=None,
                          data_release="dr1", wmatrix=None, kmax_cov=None):
    """Windowed Fourier σ of the measurement a DESI-fiducial analysis makes of
    universe θ -- the Fourier counterpart of `config_space.fixed_template_sigmas`
    (bao/§127).

    1. The truth: θ's likelihood build gives θ's template and nuisances; its
       windowed model and thecov covariance are evaluated at the AP remap
       q' = D_θ / D_fid (Mpc/h), i.e. in DESI-fiducial coordinates.
    2. The analysis: the likelihood built on DESI's fiducial template, carrying the
       truth's covariance, is fitted to the truth's data vector -- α, b1, dβ, Σs with
       the likelihood's own Table 5 priors, the pcs broadband marginalised exactly
       (it is linear), b1 and dβ inside Table 5's flat bounds.
    3. desilike's Fisher of that likelihood at the best fit, marginalised to the
       q's, as a Gaussian likelihood times Table 5's flat α box
       (`config_space.alpha_box_posterior`).

    Returns run_fisher's dict (2x2 D/r_d covariance + the D/r_d it is relative to)
    plus chi2_min and alpha_bias_*.
    """
    from scipy.optimize import least_squares
    from desilike_emulator.bao import config_space as cs
    import util

    N = float(sample["N_tracers"])
    theta, hrdrag = _to_bao_cosmo_params(sample)
    area = _resolve_area(area, tracer_bin, data_release)
    apmode = "qiso" if core.is_iso_tracer_bin(tracer_bin, data_release) else "qparqper"
    if z_eff is None:
        z_eff = float(util.effective_redshift(tracer_bin, n_tracers=N, data_release=data_release))
    # Both builds go through `_build_prod_info`, the production build (§129),
    # so the window, kmax and apmode are specified once; `cosmo`, `cov_params`
    # and `cov_override` are this analysis's deliberate additions.
    build = dict(tracer_bin=tracer_bin, zrange=zrange, z_eff=float(z_eff),
                 area=area, data_release=data_release, kmax_cov=kmax_cov,
                 wmatrix=wmatrix, windowed_cov=True)
    fid = _fid_cosmology()

    # The AP remap and the truth's α, from the two cosmologies' backgrounds (the
    # same quantities the templates carry as *_fid; h is common, so Mpc/h ratios
    # are distance ratios). Computed before any build: the truth covariance must
    # be evaluated inside its build (see core's cov_params note).
    cosmo_t = core.get_cosmo(("DESI", dict(theta)))
    zz = float(z_eff)
    ct, cf = cosmo_t, fid["cosmo"]   # as desilike's template: DH ∝ 1/efunc, DM = comoving_angular_distance
    DH_ratio = float(cf.efunc(zz) / ct.efunc(zz))
    DM_ratio = float(ct.comoving_angular_distance(zz) / cf.comoving_angular_distance(zz))
    rd_ratio = float(cosmo_t.rs_drag / fid["cosmo"].rs_drag)
    remap = cs._q_params(apmode, DH_ratio, DM_ratio)
    a_par, a_per = DH_ratio / rd_ratio, DM_ratio / rd_ratio

    info_t = _build_prod_info(N, theta, hrdrag, cosmo=cosmo_t, cov_params=remap,
                              **build)
    cov_t = np.asarray(info_t["cov_components"]["C_total"])
    like_t, obs_t = info_t["likelihood"], info_t["observable"]
    # Evaluate through the LIKELIHOOD (the pipeline root), never the observable.
    like_t(**{**info_t["params"], **remap})
    data = np.array(obs_t.flattheory, dtype=np.float64)
    tt = info_t["template"]

    # The analysis likelihood: fiducial template, truth covariance.
    info_f = _build_prod_info(N, fid["theta"], fid["hrdrag"], cosmo=fid["cosmo"],
                              cov_override=cov_t, **build)
    like, obs_f, P_f = info_f["likelihood"], info_f["observable"], dict(info_f["params"])
    like(**P_f)
    tf = info_f["template"]
    varied = [p for p in like.varied_params]
    lin = [str(p) for p in varied if str(p)[:2] in ("al", "bl")]
    nl = [str(p) for p in varied if str(p)[:2] not in ("al", "bl")]
    priors = {str(p): (float(p.prior.loc), float(p.prior.scale)) for p in varied
              if str(p) in nl and getattr(p.prior, "dist", None) == "norm"}

    def model(p):
        like(**p)
        return np.array(obs_f.flattheory, dtype=np.float64)

    s8 = float(tt.sigma8_fid) / float(tf.sigma8_fid)
    start = {**P_f, **{k: 0.0 for k in lin}, "b1": P_f["b1"] * s8,
             **cs._q_params(apmode, a_par, a_per)}
    if "dbeta" in nl:
        start["dbeta"] = float(tt.fsigma8_fid) / float(tf.fsigma8_fid)
    base = model(start)
    BB = np.stack([model({**start, k: 1.0}) - base for k in lin], axis=1) if lin else np.zeros((data.size, 0))
    L = np.linalg.cholesky(0.5 * (cov_t + cov_t.T))
    Q, _ = np.linalg.qr(np.linalg.solve(L, BB)) if lin else (np.zeros((data.size, 0)), None)
    white = np.linalg.solve(L, data)
    lo = np.array([cs._DESI_FLAT_BOUNDS.get(k, (-np.inf, np.inf))[0] for k in nl])
    hi = np.array([cs._DESI_FLAT_BOUNDS.get(k, (-np.inf, np.inf))[1] for k in nl])

    def residuals(x):
        p = {**start, **dict(zip(nl, x))}
        r = white - np.linalg.solve(L, model(p))
        r = r - Q @ (Q.T @ r)
        return np.concatenate([r, [(p[k] - priors[k][0]) / priors[k][1] for k in nl if k in priors]])

    x0 = np.clip(np.array([float(start.get(k, 1.0)) for k in nl]), lo, hi)
    sol = least_squares(residuals, x0, x_scale=np.maximum(np.abs(x0), 0.1),
                        bounds=(lo, hi), xtol=1e-10, ftol=1e-12)
    best = {**start, **dict(zip(nl, sol.x))}
    chi2 = float(np.sum(sol.fun ** 2))

    F_q = _q_fisher_from_bao_likelihood_info({"likelihood": like, "params": best})
    q_names = ["qiso"] if apmode == "qiso" else ["qpar", "qper"]
    _, cov_q, sd_iso = cs.alpha_box_posterior(apmode, [best[k] for k in q_names], F_q)

    # Relative to the fiducial template's D/r_d, normalised to the sampled hrdrag
    # exactly as core.fid_over_rd does for the truth.
    DH_t, _, _ = core.fid_over_rd(tt, info_t["rd"] * core._H_FID)
    norm = DH_t / float(tt.DH_over_rd_fid)
    DH_f, DM_f, DV_f = (float(tf.DH_over_rd_fid) * norm, float(tf.DM_over_rd_fid) * norm,
                        float(tf.DV_over_rd_fid) * norm)
    J = np.array([[DH_f], [DM_f]]) if apmode == "qiso" else np.diag([DH_f, DM_f])
    cov_phys = J @ cov_q @ J.T
    out = dict(zip(TARGET_NAMES, cov_phys[_TRIU_I, _TRIU_J]))
    out.update(DH_over_rd_fid=DH_f, DM_over_rd_fid=DM_f, DV_over_rd_fid=DV_f,
               chi2_min=chi2, template="desi_fiducial")
    if apmode == "qiso":
        a_iso = a_par ** (1.0 / 3.0) * a_per ** (2.0 / 3.0)
        out["alpha_bias_iso"] = float(best["qiso"] / a_iso - 1.0)
    else:
        out["alpha_bias_par"] = float(best["qpar"] / a_par - 1.0)
        out["alpha_bias_per"] = float(best["qper"] / a_per - 1.0)
        out["sigma_DV_over_rd"] = float(sd_iso * DV_f)
    return out


def _fisher_targets_to_emulator_targets(
    targets: Dict[str, float],
    tracer_bin: str,
    data_release: str = "dr1",
) -> List[float]:
    """Convert run_fisher output to per-tracer emulator training targets."""
    if core.is_iso_tracer_bin(tracer_bin, data_release):
        triplet = _cov_to_sigma_triplet(targets)
        return [triplet[2]]

    c_hh = float(targets["cov_DH_over_rd_DH_over_rd"])
    c_hm = float(targets["cov_DH_over_rd_DM_over_rd"])
    c_mm = float(targets["cov_DM_over_rd_DM_over_rd"])
    s_dh = float(np.sqrt(max(c_hh, 0.0)))
    s_dm = float(np.sqrt(max(c_mm, 0.0)))
    denom = max(s_dh * s_dm, 1e-30)
    rho = float(np.clip(c_hm / denom, -core._RHO_CLIP, core._RHO_CLIP))
    return [s_dh, s_dm, rho]


def _cov_to_sigma_triplet(targets: Dict[str, float]) -> List[float]:
    """Convert the 2x2 (DH/rd, DM/rd) Fisher covariance from run_fisher into the
    unified distance-error triplet [σ(DH/rd), σ(DM/rd), σ(DV/rd)].

    σ(DV/rd) uses the AP combination DV/rd = (z·(DM/rd)²·(DH/rd))^(1/3), i.e.
    d ln DV = (1/3) d ln DH + (2/3) d ln DM, evaluated at the fiducial D/rd:
        Var(DV/rd)/(DV/rd)² = (1/9)Var(DH)/DH² + (4/9)Var(DM)/DM²
                              + (4/9)Cov(DH,DM)/(DH·DM).
    """
    c_hh = float(targets["cov_DH_over_rd_DH_over_rd"])
    c_hm = float(targets["cov_DH_over_rd_DM_over_rd"])
    c_mm = float(targets["cov_DM_over_rd_DM_over_rd"])
    x = float(targets["DH_over_rd_fid"])
    y = float(targets["DM_over_rd_fid"])
    dv = float(targets["DV_over_rd_fid"])
    s_dh = float(np.sqrt(max(c_hh, 0.0)))
    s_dm = float(np.sqrt(max(c_mm, 0.0)))
    var_lnDV = c_hh / (9.0 * x * x) + 4.0 * c_mm / (9.0 * y * y) + 4.0 * c_hm / (9.0 * x * y)
    s_dv = float(dv * np.sqrt(max(var_lnDV, 0.0)))
    return [s_dh, s_dm, s_dv]


# ===========================================================================
# Multiprocessing workers (top-level + picklable for the spawn Pool)
# ===========================================================================
def _worker_run_fisher(args_tuple):
    """Legacy cov-triplet worker. Returns (sample, target_vals, tb_str) where
    tb_str is None on success, a traceback string on failure, and
    "non-finite target values" if the Fisher returned non-finite targets."""
    sample, tracer_bin, zrange, z_eff, param_defaults, area, nz_slices_path = args_tuple
    try:
        targets = run_fisher(
            sample,
            tracer_bin=tracer_bin,
            zrange=zrange,
            z_eff=z_eff,
            param_defaults=param_defaults,
            area=area,
            nz_slices_path=nz_slices_path,
            # The legacy 2x2 contract is the UNWINDOWED forecast. It used to get
            # that by inheriting run_fisher's default, which is now the
            # production cell; it asks for it by name instead.
            windowed_cov=False,
        )
        target_vals = [targets[t] for t in TARGET_NAMES]
        if not all(np.isfinite(v) for v in target_vals):
            return None, None, "non-finite target values"
        return sample, target_vals, None
    except Exception:
        return None, None, traceback.format_exc()


def production_wmatrix(tracer_bin: str, kmax_cov: float, data_release: str = "dr1"):
    """The window matrix the label worker uses, cached per process by
    `bao_fit_wmatrix`.

    It depends only on (tracer, grid, apmode) -- nothing about the design point
    -- so a spawn worker pays for it once. One definition, so a caller that
    wants "what the labels use" cannot end up with a different grid or apmode
    (S128).
    """
    from desilike_emulator.bao import windowed_cov as _wc
    apmode = ("qiso" if core.is_iso_tracer_bin(tracer_bin, data_release)
              else "qparqper")
    return _wc.bao_fit_wmatrix(tracer_bin, kmax=float(kmax_cov), apmode=apmode)


def _build_prod_info(N_tracers, theta_cosmo, hrdrag, tracer_bin="LRG2",
                     zrange=None, z_eff=None, area=None, data_release="dr1",
                     windowed_cov=True, wmatrix=None, kmax_cov=None, **kwargs):
    """The production `build_bao_likelihood` call, assembled in ONE place.

    Everything that claims to reproduce the labels reaches the builder through
    here -- `run_fisher` (via `get_bao_fisher_covariance`) and, through
    `build_prod_likelihood`, the regression harness -- so the window, the kmax
    and the apmode cannot be specified two ways. `windowed_cov=True` with no
    `wmatrix` resolves the label worker's window; `kmax_cov=None` is
    `core.LABEL_KMAX_COV`.
    """
    if kmax_cov is None:
        kmax_cov = core.LABEL_KMAX_COV
    if windowed_cov and wmatrix is None:
        wmatrix = production_wmatrix(tracer_bin, kmax_cov, data_release)
    call = dict(
        N_tracers=float(N_tracers),
        theta_cosmo=theta_cosmo,
        hrdrag=hrdrag,
        tracer_bin=tracer_bin,
        zrange=zrange,
        z_eff=z_eff,
        area=_resolve_area(area, tracer_bin, data_release),
        data_release=data_release,
        kmax_cov=float(kmax_cov),
        apmode=("qiso" if core.is_iso_tracer_bin(tracer_bin, data_release)
                else "qparqper"),
        wmatrix=wmatrix,
        windowed_cov=bool(windowed_cov),
        **kwargs,
    )
    info = build_bao_likelihood(**call)
    # Everything the builder actually resolved, defaults included, minus the
    # per-sample inputs: what DEFINES the build. The regression harness records
    # this instead of describing the configuration in words (shapefit/§164).
    from util import resolved_call
    info["build_args"] = resolved_call(build_bao_likelihood, call,
                                       exclude=("N_tracers", "theta_cosmo", "hrdrag"))
    return info


def build_prod_likelihood(sample, tracer_bin="LRG2", **kwargs):
    """`build_bao_likelihood` for one SAMPLE, in the labels' own configuration.

    The same build `run_fisher` makes -- both go through `_build_prod_info` --
    taking the emulator's sample (N_tracers + cosmology) rather than desilike's
    parameters. The regression harness uses it: until bao/§128 it called
    `build_bao_likelihood` directly and inherited `windowed_cov=False`, so the
    Fourier arm of the golden was the UNWINDOWED forecast while the labels have
    been windowed since §106.
    """
    theta_cosmo, hrdrag = _to_bao_cosmo_params(sample)
    return _build_prod_info(sample["N_tracers"], theta_cosmo, hrdrag,
                            tracer_bin=tracer_bin, **kwargs)


def fisher_sigma_task(args_tuple) -> Dict[str, float]:
    """The label generator's Fisher for one `_worker_run_fisher_sigma` task tuple,
    returned as run_fisher's raw dict (2x2 covariance + fiducial D/rd) rather
    than projected onto emulator targets.

    The worker is this plus `_fisher_targets_to_emulator_targets`. The closure
    test (`desi_reference._prod_fourier_targets`) calls it directly because it
    needs the full triplet and the fiducial distances, which the targets drop --
    and calling the worker's own body is what keeps the two from drifting.
    """
    (sample, tracer_bin, zrange, z_eff, param_defaults, area, nz_slices_path,
     data_release, windowed, kmax_cov) = args_tuple[:10]
    fixed_template = bool(args_tuple[10]) if len(args_tuple) > 10 else False
    # S106. Without this the generator emitted UNWINDOWED labels: the
    # payload carried no windowing and `run_fisher` defaults it off, so
    # `--space fourier` produced the arm S101 measured well short of DESI
    # while the windowed one sat at 0.88-1.23.
    #
    # The wmatrix is built HERE rather than pickled per task. It depends
    # only on (tracer, grid, apmode) -- nothing about the design point --
    # and `bao_fit_wmatrix` caches it per process, so a spawn worker pays
    # for it once. Shipping one per sample would pay it every sample.
    wmatrix = production_wmatrix(tracer_bin, kmax_cov, data_release) if windowed else None
    if fixed_template:
        if not windowed or nz_slices_path is not None:
            raise NotImplementedError("fixed_template needs the windowed, unsliced path")
        return fixed_template_fisher(
            {**(param_defaults or {}), **sample}, tracer_bin=tracer_bin, zrange=zrange,
            z_eff=z_eff, area=area, data_release=data_release, wmatrix=wmatrix,
            kmax_cov=kmax_cov)
    return run_fisher(
        sample,
        tracer_bin=tracer_bin,
        zrange=zrange,
        z_eff=z_eff,
        param_defaults=param_defaults,
        area=area,
        nz_slices_path=nz_slices_path,
        data_release=data_release,
        # N_tracers reaches the kernels through this call: core passes
        # `n_factor=_nz_scale_factor(...)` into `windowed_gaussian_cov`,
        # which applies the S122 block rescale (terms 9-13 x r, 14 x r^2).
        # So the density axis comes with the windowing, not separately.
        windowed_cov=bool(windowed),
        wmatrix=wmatrix,
        kmax_cov=kmax_cov,
    )


def _worker_run_fisher_sigma(args_tuple):
    """Fourier-space worker for the unified emulator generator. Same Fisher as
    _worker_run_fisher, but emits per-tracer emulator targets (σ_DV for isotropic
    tracers; σ_DH, σ_DM, ρ for anisotropic). Top-level + picklable for the spawn
    Pool. Returns (sample, target_vals, tb_str)."""
    sample, tracer_bin, data_release = args_tuple[0], args_tuple[1], args_tuple[7]
    try:
        targets = fisher_sigma_task(args_tuple)
        target_vals = _fisher_targets_to_emulator_targets(targets, tracer_bin, data_release)
        if not all(np.isfinite(v) for v in target_vals):
            return None, None, "non-finite target values"
        from desilike_emulator.bao.config_space import FIT_DIAGNOSTICS
        diag = {f"fit_{k}": targets[k] for k in FIT_DIAGNOSTICS if k in targets}
        return sample, target_vals, None, diag
    except Exception:
        return None, None, traceback.format_exc()


# ===========================================================================
# Legacy CLI: Fourier cov-triplet training data
# (the unified σ-triplet CLI is generate_covar_data.py --space fourier)
# ===========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate training data for a BAO Fisher error emulator "
                    "(Fourier-space 2x2 covariance triplet)."
    )
    parser.add_argument("--n-samples", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--sigma-clip", type=float, default=4.0)

    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes (default: 1 = serial).",
    )
    parser.add_argument(
        "--tracer-bin",
        dest="tracer_bin",
        type=str,
        default="LRG2",
        choices=TRACER_TYPE_CHOICES,
        help="DESI tracer bin key (must match tracers.yaml).",
    )
    parser.add_argument(
        "--z-eff",
        type=float,
        default=None,
        help="Effective redshift. If omitted, defaults to tracer-bin config.",
    )
    parser.add_argument(
        "--zrange",
        type=float,
        nargs=2,
        default=None,
        metavar=("Z_MIN", "Z_MAX"),
        help="Redshift bin edges for the footprint volume. If omitted, defaults to tracer-bin config.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Tracer name prefix for saved files (e.g. 'LRG1' -> LRG1_train.npz). Defaults to --tracer-bin.",
    )
    parser.add_argument(
        "--version",
        type=int,
        default=None,
        help="Explicit version number for the training_data/v{N} directory. "
             "If omitted, auto-increments to the next available version.",
    )
    parser.add_argument(
        "--data-release", type=str, default="dr1", choices=["dr1", "dr2"],
        help="DESI release whose 'passed' counts anchor the N_tracers box "
             "(box = tracers.yaml low/high FACTORS x passed[data_release]).",
    )
    parser.add_argument(
        "--ntracers-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("NTRACERS_LOW", "NTRACERS_HIGH"),
        help="Override the N_tracers prior with ABSOLUTE bounds. Default is "
             "tracers.yaml low/high factors x the --data-release passed count.",
    )
    parser.add_argument(
        "--priors-json",
        type=str,
        default="",
        help=(
            "JSON dictionary of priors, e.g. "
            '\'{"N_tracers":{"dist":"uniform","low":1e5,"high":1e7}}\''
        ),
    )
    parser.add_argument(
        "--cosmo-model",
        type=str,
        default="base",
        choices=list(COSMO_MODELS.keys()),
        help="Cosmology model determining which params are varied (default: base).",
    )
    parser.add_argument(
        "--area",
        type=float,
        default=None,
        help="Effective survey area in deg^2, for the survey shell volume "
             "(core.comoving_shell_volume). Default: "
             "resolved per tracer from tracers.yaml (see _resolve_area).",
    )
    parser.add_argument(
        "--nz-slices-path",
        type=str,
        default=None,
        help=(
            "Optional path to a parsed *_nz_slices.csv file. "
            "If provided, N_tracers is distributed across redshift slices "
            "using slice_fraction and Fisher information is summed over slices."
        ),
    )
    sys.argv = [a for a in sys.argv if a.strip()]
    args = parser.parse_args()

    tracer_bin_cfg = get_tracer_config(args.tracer_bin, data_release=args.data_release)
    zrange = tuple(args.zrange) if args.zrange is not None else tuple(tracer_bin_cfg["zrange"])
    z_eff = args.z_eff if args.z_eff is not None else float(tracer_bin_cfg["z_eff"])

    cosmo_model = args.cosmo_model
    model_params = COSMO_MODELS[cosmo_model]

    if args.priors_json:
        priors = parse_priors(args.priors_json)
    else:
        varied_keys = ["N_tracers"] + model_params
        priors = {k: dict(DEFAULT_PRIORS[k]) for k in varied_keys}

    if args.ntracers_range is not None:
        nt_low, nt_high = args.ntracers_range
    else:
        nt_low, nt_high = ntracers_range(args.tracer_bin, args.data_release)
    priors["N_tracers"] = {"dist": "uniform", "low": nt_low, "high": nt_high}

    all_cosmo_keys = {"Om", "Ok", "w0", "wa", "hrdrag"}
    fixed_keys = all_cosmo_keys - set(model_params)
    param_defaults = {k: PARAM_DEFAULTS[k] for k in fixed_keys if k in PARAM_DEFAULTS}

    constraints = {
        name: spec for name, spec in CONSTRAINTS.items()
        if all(p in model_params for p in spec["params"])
    }

    save_path = os.path.abspath(
        args.save_path if args.save_path else
        get_default_save_path(analysis="bao", quantity="covar",
                              cosmo_model=cosmo_model, data_release=args.data_release)
    )

    print(f"Tracer bin: {args.tracer_bin}")
    print(f"Tracer bin config: {tracer_bin_cfg}")
    print(f"Cosmo model: {cosmo_model} (varied: {model_params})")
    if param_defaults:
        print(f"Fixed params: {param_defaults}")
    print(
        f"N_tracers prior: [{priors['N_tracers']['low']:.3g}, "
        f"{priors['N_tracers']['high']:.3g}]"
    )
    print("Using priors:", priors)
    print(f"Active constraints: {list(constraints.keys())}")
    print(f"Redshift range: {zrange}, z_eff = {z_eff:.3f}")
    print("Writing dataset to:", save_path)
    print(f"Area: "
          f"{'per-tracer from tracers.yaml' if args.area is None else f'{args.area:.3f} deg^2'}")
    if args.nz_slices_path:
        print(f"Using n(z) slices: {args.nz_slices_path}")

    try:
        param_names, X, y = generate_dataset(
            priors=priors,
            n_samples=args.n_samples,
            tracer_bin=args.tracer_bin,
            zrange=zrange,
            z_eff=z_eff,
            batch_size=args.batch_size,
            seed=args.seed,
            sigma_clip=args.sigma_clip,
            workers=args.workers,
            param_defaults=param_defaults,
            constraints=constraints,
            area=args.area,
            nz_slices_path=args.nz_slices_path,
            worker_fn=_worker_run_fisher,
        )
        print(f"Generated dataset with shape X={X.shape}, y={y.shape}")
        save_dataset(
            save_path=save_path,
            param_names=param_names,
            X=X,
            y=y,
            test_size=args.test_size,
            target_names=TARGET_NAMES,
            name=args.name if args.name is not None else args.tracer_bin,
            version=args.version,
        )
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
