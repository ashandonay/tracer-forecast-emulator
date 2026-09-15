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


# ===========================================================================
# Fisher reduction (copied from bao/fourier_space.py — small, pure-numpy,
# already generic in the kept-parameter name list)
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


def _cov_keep_from_fisher_matrix(
    F_matrix: np.ndarray,
    all_names: List[str],
    keep_names: List[str],
) -> np.ndarray:
    """Marginalized covariance of ``keep_names`` from a full Fisher matrix
    (Cholesky Schur solve; marginalizes every other parameter in the slice)."""
    F_matrix = _regularize_fisher_matrix(F_matrix)
    keep_idx = [all_names.index(p) for p in keep_names]

    E = np.zeros((F_matrix.shape[0], len(keep_idx)))
    for j, idx in enumerate(keep_idx):
        E[idx, j] = 1.0

    try:
        c, low = cho_factor(F_matrix, check_finite=False)
        cov_subset = cho_solve((c, low), E, check_finite=False)
        cov_keep = cov_subset[np.ix_(keep_idx, range(len(keep_idx)))]
    except np.linalg.LinAlgError:
        cov_full = np.linalg.pinv(F_matrix, rcond=1e-12)
        cov_keep = cov_full[np.ix_(keep_idx, keep_idx)]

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

    f_sigmar_fid = float(info["f_sigmar_fid"])
    J = np.diag([1.0, 1.0, f_sigmar_fid, 1.0])
    J[2, 3] = desi_reference._SF_DM_COEFF * f_sigmar_fid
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
    windowed_cov: bool = False,
    wmatrix=None,
) -> Dict[str, float]:
    """Convert a sample dict (N_tracers + cosmo params) to the 10 emulator
    targets, plus bookkeeping extras (z_eff, f_sigmar_fid, m_fid).

    `windowed_cov` swaps the unwindowed Gaussian for the thecov survey-kernel
    construction and drops the SSC term (S108-S115). The kernels are frame-fixed
    at N=1.0 per tracer, so they are loaded once per worker process and cached;
    only the P contraction is redone per sample. S107 measured the frame-fixing
    approximation at 2.96% at the design-box edge in N_tracers.

    `wmatrix` convolves the THEORY with the same survey window, and must move
    WITH `windowed_cov` -- this raises otherwise (S151). Until then the flag
    below reached the covariance alone, which is not "windowing half-applied"
    but a fourth, worse object: S149's crossing puts the covariance-only cell at
    D_J 1.572, against 1.448 for no window at all and 0.828 for both. Every
    validation number since S128a is the both-on cell, so this is also the only
    combination the labels have ever been checked in."""
    if param_defaults:
        sample = {**param_defaults, **sample}

    N_tracers = float(sample["N_tracers"])
    theta_cosmo = sf_core._to_shapefit_cosmo_params(sample)

    kwargs = {}
    if theory_cls is not None:
        kwargs["theory_cls"] = theory_cls
    if theory_kwargs is not None:
        kwargs["theory_kwargs"] = theory_kwargs

    # `build_shapefit_likelihood` deliberately allows the mixed cells -- S149's
    # crossing is built out of them. This path is not diagnostics, it is the one
    # that emits emulator LABELS, so it refuses them here instead.
    if bool(windowed_cov) != (wmatrix is not None):
        raise ValueError(
            f"windowed_cov and wmatrix must be set together: "
            f"windowed_cov={windowed_cov}, "
            f"wmatrix={'set' if wmatrix is not None else 'None'}. Either alone "
            f"pairs a covariance with derivatives describing a DIFFERENT "
            f"observable; the covariance-only cell measured D_J 1.572 against "
            f"1.448 with no window at all (S149). Build the window with "
            f"window_matrix.fit_wmatrix(tracer_bin).")

    info = sf_core.build_shapefit_likelihood(
        N_tracers=N_tracers,
        theta_cosmo=theta_cosmo,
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
def _worker_run_fisher_targets(args_tuple):
    """Covar worker. The task tuple carries `data_release` (as the mean worker's
    always has): without it this fell back to run_fisher's data_release="dr1"
    default, so a dr2 run would have been saved under dr2/ by
    get_default_save_path while being generated from dr1 n(z) slices and the
    dr1 z_eff. Harmless today only because --data-release is choices=["dr1"]."""
    # 8th element is `windowed_cov` (S108-S115). Unpacked with a default so a
    # 7-element tuple from an older caller still works rather than raising in a
    # spawn worker, where the traceback is easy to lose.
    (sample, tracer_bin, zrange, z_eff, param_defaults, area,
     data_release) = args_tuple[:7]
    windowed_cov = bool(args_tuple[7]) if len(args_tuple) > 7 else False
    try:
        # S151. The window matrix is built HERE rather than shipped in the task
        # tuple: it depends only on (tracer, fit grid) -- nothing about the
        # design point -- and `fit_wmatrix` caches it per process, so a spawn
        # worker pays for it once. One per task would pay for it every sample,
        # and pickling a Hankel matrix per sample on top of that.
        #
        # Without this the generator's `--windowed` produced the covariance-only
        # cell, which is not a partial improvement but S149's WORST corner
        # (D_J 1.572 against 1.448 unwindowed). `run_fisher` now refuses that
        # pairing outright.
        wmatrix = None
        if windowed_cov:
            from desilike_emulator.shapefit import window_matrix as _wmx
            wmatrix = _wmx.fit_wmatrix(tracer_bin)
        targets = run_fisher(
            sample,
            tracer_bin=tracer_bin,
            zrange=zrange,
            z_eff=z_eff,
            param_defaults=param_defaults,
            area=area,
            data_release=data_release,
            # N_tracers reaches the frozen kernels through this call:
            # `core` passes `n_factor=bao_core._nz_scale_factor(...)` into
            # `windowed_gaussian_cov`, which applies the S122 block rescale
            # (terms 9-13 x r, 14 x r^2). The density axis comes with the
            # windowing, not separately. The COSMOLOGY axis does not: the
            # kernels stay frozen at the fiducial (S145a/S145c, both tiers
            # gated off), which is a known and measured bias in the labels.
            windowed_cov=windowed_cov,
            wmatrix=wmatrix,
        )
        target_vals = [targets[t] for t in TARGET_NAMES]
        if not all(np.isfinite(v) for v in target_vals):
            return None, None, "non-finite target values"
        return sample, target_vals, None
    except Exception:
        return None, None, traceback.format_exc()


def _worker_run_mean_targets(args_tuple):
    """Mean-pipeline worker: (cosmology, N_tracers) -> (qiso, qap, f_sigmar, m).

    z_eff is derived PER SAMPLE from the sampled cosmology and N_tracers, not
    frozen at the fiducial. Both dependencies are real and neither cancels:

      - N_tracers, because the FKP weight is not linear in n̄ (bao core
        `util.effective_redshift`); up to 1.22% across the emulator box on LRG3.
      - cosmology, through the comoving shell volumes; up to 1.1% on QSO
        across the prior box.

    Freezing z_eff also made mu and C inconsistent: the covar pipeline has
    always derived z_eff from the sampled cosmology, so the mean and the
    covariance of the SAME per-tracer Gaussian likelihood were evaluated at
    different redshifts. See shapefit CHANGELOG S42.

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
    """z_eff at THIS sample's cosmology and N_tracers."""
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
            z=float(key[1]),
            fiducial="DESI",
            with_now="peakaverage",
        )
        _MEAN_EXTRACTOR_CACHE[key] = extractor
        while len(_MEAN_EXTRACTOR_CACHE) > _MEAN_EXTRACTOR_MAXSIZE:
            _MEAN_EXTRACTOR_CACHE.popitem(last=False)
    return _MEAN_EXTRACTOR_CACHE[key]
