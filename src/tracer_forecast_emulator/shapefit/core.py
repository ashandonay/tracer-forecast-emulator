"""Shared core for the full-shape (ShapeFit) Fisher forecast pipeline.

Parallel to ``bao/core.py`` but for a pre-reconstruction full-shape analysis:
per DESI tracer bin, map ``(N_tracers, cosmology)`` to the Fisher forecast of
the ShapeFit compressed parameters ``(qiso, qap, f_sigmar, m)``.

Design decisions (see shapefit/README.md):

- Template: ``ShapeFitPowerSpectrumTemplate(apmode="qisoqap",
  with_now="peakaverage")``. ``with_now`` MUST be explicit, so that an upstream
  default change cannot silently redefine the labels — that is the standing
  lesson, and it is why this is spelled out rather than inherited. The VALUE is
  ``'peakaverage'``: REPT overrides this argument unconditionally, so
  the production path resolves there regardless, and it is what DESI's own
  full-shape baseline (also desilike REPT) therefore ran. NB the
  ``'peakaverage'`` instability recorded for the BAO path (bao/core.py:1641,
  sigma mislabelled ~2x, chaotic w0 sensitivity) is a real risk carried into
  this choice. ``dn`` stays fixed
  (un-fixing it changes the definition of ``m``).
- Theory: ``REPTVelocileptorsTracerPowerSpectrumMultipoles`` by default,
  pluggable via ``theory_cls``. This is DESI's own baseline -- 2024 V Sec. 4.7
  item 2, "We select velocileptors with its EPT option as our baseline choice"
  -- and with ``prior_basis='physical'`` it varies exactly DESI's Table 4 set
  (b1p, b2p, bsp, alpha0p, alpha2p, sn0p, sn2p) at their prior widths, all
  marginalised by the Schur reduction. Kaiser remains available and is a
  different model, not an approximation to this one: it under-reports sigma by
  1.6-2.1x and inverts two correlation signs on every tracer.
- Broadband: none, in the polynomial sense -- DESI full-shape has no broadband
  basis either. The EFT counterterms and stochastic terms above ARE the
  small-scale freedom. Do not graft the BAO 'pcs' basis onto full shape.
- Pre-recon everywhere: no reconstruction template, no Sigma_post, no
  smoothing_scale/bias_recon modelling, no shifted-random shot-noise boost.
  Damping fiducials are the pre-recon (linear + 1-loop) Sigma_perp/Sigma_par
  with the HOD FoG dispersion added in quadrature along the LOS.
- All 6 tracers are fit anisotropically with ells (0, 2) over
  klim [0.02, 0.2, 0.005] (DESI KP4.5 reference config). There is no
  iso/aniso split — that is a BAO-recon convention, not a full-shape one.
- Survey physics (HOD b1 + assembly bias + interlopers, n(z) slices, FKP
  V_eff -> n_eff mapping, SSC) is imported from ``bao/core.py`` unchanged;
  only the k-band Fisher kernel is full-shape specific (dF/dk ~ k^2 over the
  fit band instead of the Silk-damped BAO kernel).
"""
import os

# Set display/backend env vars before any library imports can trigger X11 or GPU probes.
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# In spawned worker processes, additionally suppress all C-level stderr.
if os.environ.get("_PREP_COVAR_WORKER") == "1":
    os.environ.pop("DISPLAY", None)
    warnings.filterwarnings("ignore")
    _devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(_devnull_fd, 2)
    os.close(_devnull_fd)


import numpy as np
from scipy.optimize import brentq

# numpy 2.0 renamed trapz -> trapezoid; this env is pinned at 1.26.4 for the
# frozen desilike/cosmoprimo SHAs. bao/core.py:27 installs the same shim (for
# velocileptors), and importing it below would supply this one as a side effect
# -- but module-level np.trapezoid calls here would then depend on import order.
# Guard locally instead.
if not hasattr(np, "trapezoid"):
    np.trapezoid = np.trapz


# FFTW plans must not be chosen by timing. velocileptors -- REPT's
# engine -- builds its spherical-Bessel FFTs with `pyfftw.FFTW(...)` and no
# `flags`, i.e. FFTW's default FFTW_MEASURE, which TIMES candidate algorithms
# and keeps the fastest. Under CPU load the timings change, a different
# algorithm wins, and it rounds differently: 12 concurrent builds of one
# LRG2 forecast gave 6 distinct answers (up to 3.7e-11 in the 4x4, 1.5e-8 in
# a full dump). With FFTW_ESTIMATE, which plans without measuring, the same 12
# agree bit for bit, and a build is marginally FASTER (30.3 s vs 31.1 s,
# measurement not being free). velocileptors is pinned and third-party, so the
# plan flags are rewritten here: any timing-based planner (MEASURE, PATIENT,
# EXHAUSTIVE) becomes ESTIMATE, every other flag is kept, and a call with no
# flags gets ESTIMATE. Idempotent.
_TIMED_PLANNERS = {"FFTW_MEASURE", "FFTW_PATIENT", "FFTW_EXHAUSTIVE"}


def _deterministic_fftw_plans() -> None:
    try:
        import pyfftw
    except ImportError:          # velocileptors then cannot run either
        return
    if getattr(pyfftw.FFTW, "_deterministic_plans", False):
        return
    _FFTW = pyfftw.FFTW

    def FFTW(*args, **kwargs):
        flags = tuple(kwargs.pop("flags", ()) or ())
        flags = tuple(f for f in flags if f not in _TIMED_PLANNERS)
        kwargs["flags"] = ("FFTW_ESTIMATE",) + flags
        return _FFTW(*args, **kwargs)

    FFTW._deterministic_plans = True
    FFTW.__wrapped__ = _FFTW
    pyfftw.FFTW = FFTW


_deterministic_fftw_plans()

# Suppress desilike import-time warnings (e.g. missing interpax/jax) before importing
warnings.filterwarnings("ignore")

from desilike.likelihoods.galaxy_clustering import ObservablesGaussianLikelihood
from desilike.observables.galaxy_clustering import (
    ObservablesCovarianceMatrix,
    TracerPowerSpectrumMultipolesObservable,
)
from desilike.observables.galaxy_clustering.covariance import BaseFootprint
from desilike.theories.galaxy_clustering import (
    KaiserTracerPowerSpectrumMultipoles,
    REPTVelocileptorsTracerPowerSpectrumMultipoles,
    ShapeFitPowerSpectrumTemplate,
)
from desilike.theories.primordial_cosmology import get_cosmo

from tracer_forecast_emulator.util import effective_redshift, get_tracer_config, tracer_area

# Shared survey-physics + sampling machinery from the production BAO pipeline.
from tracer_forecast_emulator.bao import core as bao_core


warnings.filterwarnings("default")
warnings.filterwarnings("ignore", message=".*EisensteinHu.*")

# Re-exported shared engine pieces (analysis-agnostic).
generate_dataset = bao_core.generate_dataset
_worker_init = bao_core._worker_init
_RHO_CLIP = bao_core._RHO_CLIP


# ===========================================================================
# Priors / cosmology models (full-shape omega basis — matches bedcosmo's
# prior_args_fs.yaml; unlike BAO there is no (Om, hrdrag) compression, the
# full P(k) shape and amplitude are constrained).
# ===========================================================================
DEFAULT_PRIORS = {
    # Placeholder box; always overridden per tracer via util.ntracers_range.
    "N_tracers": {"dist": "uniform", "low": 1e5, "high": 1e7},
    "omega_cdm": {"dist": "uniform", "low": 0.01, "high": 0.99},
    "omega_b": {"dist": "normal", "mu": 0.02218, "sigma": 0.00055},
    "h": {"dist": "uniform", "low": 0.2, "high": 1.0},
    "ln10A_s": {"dist": "uniform", "low": 1.61, "high": 3.91},
    "n_s": {"dist": "normal", "mu": 0.9649, "sigma": 0.042},
    "w0": {"dist": "uniform", "low": -3.0, "high": 1.0},
    "wa": {"dist": "uniform", "low": -3.0, "high": 2.0},
}

CONSTRAINTS = {
    "high_z_matter_dom": {"params": ["w0", "wa"], "upper": 0.0},
}

COSMO_MODELS = {
    "base": ["omega_cdm", "omega_b", "h", "ln10A_s", "n_s"],
    "base_w": ["omega_cdm", "omega_b", "h", "ln10A_s", "n_s", "w0"],
    "base_w_wa": ["omega_cdm", "omega_b", "h", "ln10A_s", "n_s", "w0", "wa"],
}

# Fiducial values for fixed parameters.
PARAM_DEFAULTS = {"w0": -1.0, "wa": 0.0}

# The template fiducial (AbacusSummit c000 = cosmoprimo's "DESI"), as an
# emulator prior sample in the omega basis. It is the cosmology the mean labels
# are measured AGAINST and the one the fixed-template analysis fits WITH, so
# both paths read it from here rather than keeping a copy.
FIDUCIAL_SAMPLE: Dict[str, float] = {
    "omega_cdm": 0.1200,
    "omega_b": 0.02237,
    "h": 0.6736,
    "ln10A_s": 3.036394,
    "n_s": 0.9649,
}


def resolve_cosmology(spec=None) -> Dict[str, float]:
    """'fiducial' | 'dr1_map' | a dict -> the cosmology as an omega-basis sample.

    One resolver, so the Fisher, the chains and the closure cannot sit at
    different points -- mirroring bao's `core.resolve_cosmology`.
    `mcmc.cosmology` delegates here, so the closure need not import the MCMC
    module to name a cosmology.

    "fiducial"  DESI's AbacusSummit c000.
    "dr1_map"   DESI's published ShapeFit-alone MAP. Better motivated --
                the data was taken in the real universe, not the fiducial one --
                and worth +1.4 to +3.4% on sigma, uniformly toward DESI.

    ⚠ Neither is exactly DESI's configuration. Their sigma come from an EZmock
    covariance built at the FIDUCIAL, with only the theory at the best fit;
    `build_shapefit_likelihood` uses one cosmology for both. DESI's own
    covariance-at-fiducial / derivatives-at-MAP case takes a `cov_override`
    built at the fiducial (`mcmc.py --cov-at fiducial`); its effect is not
    predictable from the other two.
    """
    if spec is None or spec == "fiducial":
        return dict(FIDUCIAL_SAMPLE)
    if isinstance(spec, dict):
        return dict(spec)
    if spec == "dr1_map":
        from tracer_forecast_emulator.shapefit import desi_reference
        return desi_reference.dr1_bestfit_cosmology()
    raise ValueError(f"cosmology must be 'fiducial', 'dr1_map' or a dict, got {spec!r}")


# The coordinates `build_shapefit_likelihood` forecasts in, as in bao
# (`bao.core.COORDS`).
#   theta     the data in the sampled cosmology's own coordinates, q = 1. The
#             thecov kernels and the window are fiducial geometry, so away from
#             the fiducial the windowed forecast mixes coordinate systems.
#   fiducial  the data in DESI's fiducial coordinates, as DESI lays them out.
#             The frozen kernels and the window are exact there. The template
#             stays theta's; theta's field is seen through the AP dilation
#             q' = D_theta / D_fid at z_eff, so the Fisher is centred at q'.
#             REPT applies the full AP map, Jacobian included (velocileptors'
#             `Vfac`), so the model at q' IS theta's field in fiducial
#             coordinates -- the data vector and the covariance's theory are
#             both that model, and nothing like bao's fixed-smooth model or
#             covariance rescale is needed.
# The cosmology is theta in both: this is not a cosmology held at the fiducial
# (bedcosmo's `emulator_covariance: fiducial` is that).
COORDS = ("theta", "fiducial")

# The template fiducial's Cosmology, one instance per process so its CLASS run
# is paid once (a ("DESI", theta) tuple re-runs CLASS). It is the cosmology the
# thecov kernels and window matrices were built at (cosmoprimo's DESI()).
_FID_STATE: Dict[str, object] = {}


def fiducial_cosmology() -> Dict:
    """{'theta': cosmoprimo params, 'cosmo': Cosmology} of `FIDUCIAL_SAMPLE`."""
    if "cosmo" not in _FID_STATE:
        theta = _to_shapefit_cosmo_params({**PARAM_DEFAULTS, **FIDUCIAL_SAMPLE})
        _FID_STATE.update(theta=theta, cosmo=get_cosmo(("DESI", dict(theta))))
    return _FID_STATE


def fiducial_dilation(cosmo_t, z: float, cosmo_f=None) -> Dict[str, float]:
    """desilike's (qiso, qap) for coordinates assumed fiducial, universe theta.

    `APEffect` builds qpar = DH/DH_fid and qper = DM/DM_fid in Mpc/h (h cancels
    in both ratios), then qiso = qpar^(1/3) qper^(2/3), qap = qpar/qper. This is
    the GEOMETRIC dilation, with no r_d in it: it is what puts theta's own model
    on DESI-fiducial coordinates. DESI's compressed q's are r_d-normalized; the
    map to them is `mean_convention`'s.
    """
    if cosmo_f is None:
        cosmo_f = fiducial_cosmology()["cosmo"]
    qpar = float(cosmo_f.efunc(z) / cosmo_t.efunc(z))
    qper = float(cosmo_t.comoving_angular_distance(z)
                 / cosmo_f.comoving_angular_distance(z))
    return {"qiso": qpar ** (1.0 / 3.0) * qper ** (2.0 / 3.0), "qap": qpar / qper}


def mean_convention(theta_cosmo: Dict[str, float], cosmo, tracer_bin: str,
                    z: float, center: Dict[str, float] | None = None) -> Dict[str, float]:
    """The map from the Fisher's template parameters to the quantities the MEAN
    labels are in, at theta.

    The Fisher varies (qiso, qap, df, dm) of a template at theta, centred at
    `center` (q = 1 in theta's coordinates, q' in fiducial ones). The mean
    labels -- and so the emulator likelihood that pairs the two -- are DESI's
    compressed parameters of theta against the DESI fiducial
    (`fourier_space._worker_run_mean_targets`). The covariance labels are the
    covariance of those same quantities, as bao's are of the D/r_d its means
    predict. The map, exact in the template parameters:

        qiso_mean = qiso * qiso_DESI(theta) / center_qiso
        qap_mean  = qap  * qap_DESI(theta)  / center_qap
        m_mean    = m_DESI(theta) + j_m * dm,       j_m = sech^2(a ln s)
        f_sigmar_mean = f_sigmar_DESI(theta) * df * exp(c * j_m * dm)

    with s = r_d,theta / r_d,fid (h^-1 Mpc) and c = DESI's Eq. (4.10)
    coefficient. A dilation of theta's template moves D at theta's r_d, so it
    moves D/r_d by the same fraction. The template's tilt dm is applied about
    kp, while DESI's slope is read at kp / s (desilike's
    `ShapeFitPowerSpectrumExtractor._set_base`), where the tilt's log-slope is
    dm sech^2(a ln s). df scales f; DESI's f sigma_s8 is f times a fixed
    amplitude times exp(c m).

    The DESI values come from the mean labels' own extractor (z rounded to
    `fourier_space._MEAN_Z_QUANTUM` decimals, as the mean labels are), so the
    two label sets share one definition. At the fiducial every factor is 1 and
    the map is the template's own (f_sigmar_fid * df * exp(c dm), m = dm).
    """
    from tracer_forecast_emulator.shapefit import fourier_space as _fs
    sample = {"omega_cdm": theta_cosmo["omega_cdm"], "omega_b": theta_cosmo["omega_b"],
              "h": theta_cosmo["h"], "ln10A_s": theta_cosmo["logA"],
              "n_s": theta_cosmo["n_s"], "w0": theta_cosmo["w0_fld"],
              "wa": theta_cosmo["wa_fld"]}
    truth = _fs._truth_compressed(sample, tracer_bin, float(z))
    center = center or {"qiso": 1.0, "qap": 1.0}
    s = float(cosmo.rs_drag / fiducial_cosmology()["cosmo"].rs_drag)
    return {
        "qiso": truth["qiso"] / float(center["qiso"]),
        "qap": truth["qap"] / float(center["qap"]),
        "f_sigmar": truth["f_sigmar"],
        "m": truth["m"],
        "j_m": float(1.0 / np.cosh(_SHAPEFIT_A * np.log(s)) ** 2),
    }

# ===========================================================================
# Emulator targets: 4x4 (qiso, qap, f_sigmar, m) marginalized covariance,
# emitted as 4 marginal sigmas + 6 pairwise correlations. The sigma_/rho_
# name prefixes are load-bearing: util.transform_emulator_targets_* and the
# bedcosmo decode guards (sigma floor/ceiling, tanh rho clamp) dispatch on
# them. Same targets for every tracer (no iso/aniso split in full shape).
# NOTE: pairwise rho clamps only guarantee PSD of 2x2 sub-blocks; the
# consumer assembling the full 4x4 must apply an eigenvalue-floor/nearest-PSD
# projection (documented follow-up in bedcosmo).
# ===========================================================================
_PHYS_NAMES = ["qiso", "qap", "f_sigmar", "m"]
_TRIU_I, _TRIU_J = np.triu_indices(4, k=1)
TARGET_NAMES = [f"sigma_{name}" for name in _PHYS_NAMES] + [
    f"rho_{_PHYS_NAMES[i]}_{_PHYS_NAMES[j]}" for i, j in zip(_TRIU_I, _TRIU_J)
]
# The MEAN emulator's `m` is DESI's m: the ShapeFit shape parameter of their
# Eq. (4.9),
#     P'_lin(k) = P^fid_lin(k) exp[ (m/a) tanh(a ln(k/kp)) + n ln(k/kp) ],
# which multiplies the FIDUCIAL template, so m = 0 means no shape change. It is
# a deviation by construction and the paper calls it plain `m` -- "dm" appears
# nowhere in DESI 2024 V.
#
# desilike names things differently: ITS `m` is the absolute log-slope of the
# de-wiggled spectrum at kp (about -0.5775 at the DESI fiducial) and its `dm` is
# `m - m_fid`. So DESI's m == desilike's dm, and the mean worker reads
# `extractor.dm` while this target stays named `m`.
#
# Emitting the deviation rather than the absolute slope also removes a hazard
# from the interface: nothing downstream has to subtract a
# fiducial that turned out to be theory-dependent (REPT's attached template
# reports -0.6699 where the extractor says -0.5775).
#
# The COVAR side is untouched either way: sigma is offset-invariant, so
# sigma(m) = sigma(dm) exactly.
MEAN_TARGET_NAMES = list(_PHYS_NAMES)

# DESI KP4.5 full-shape reference fit range and multipoles.
_ELLS = (0, 2)
_KLIM = (0.02, 0.2, 0.005)

# NO PER-RELEASE AREA CONSTANT. Footprints are PER TRACER and resolve through
# `util.tracer_area(tracer, data_release)` (DESI 2024 II Table 2: BGS 7473,
# LRG 5740, ELG 5924, QSO 7249).
#
# A per-release constant is an easy error to make: 14000, the DR2 footprint,
# in a DR1 pipeline runs DR1 galaxy counts over roughly twice the sky. That
# inflates V, depresses nbar = N/V and pushes the HOD to a higher b1 for the
# same sample. Measured on LRG2 at the fiducial: b1 2.171 -> 2.418 and
# P0/DESI_measured 1.032 -> 1.250, i.e. it opens a theory amplitude
# discrepancy against DESI's own spectra. A uniform 7500 is the same error,
# smaller.

# ShapeFit template pivot/slope conventions (desilike defaults; DESI/Brieden+21).
_SHAPEFIT_KP = 0.03
_SHAPEFIT_A = 0.6


def emulator_target_names(tracer_bin: str | None = None, data_release: str = "dr1") -> List[str]:
    """Per-tracer emulator targets — identical for all tracers (API symmetry
    with bao.core.emulator_target_names)."""
    return list(TARGET_NAMES)


# Physical-domain bounds on the DERIVED Omega_m, mirroring the BAO pipeline's
# Om prior [0.01, 0.99] (and its 0 < Om+Ok < 1 convention). The raw omega box
# (omega_cdm x h) reaches Omega_m ~ 17 in the high-omega_cdm/low-h corner,
# where cosmoprimo's wallish2018 de-wiggling filter produces non-finite pknow
# (CubicSpline "`y` must contain only finite values", bao_filter.py:420) —
# every observed generator failure had Omega_m >~ 2.9. Rejecting here is a
# fail-fast domain constraint (microseconds, before any CLASS init); the
# sampling rejection loop refills. The emulator's valid domain is therefore
# Omega_m in [0.01, 0.99] — the bedcosmo prior must carry the same constraint.
_OMEGA_M_MIN = 0.01
_OMEGA_M_MAX = 0.99


def _check_omega_m(omega_cdm: float, omega_b: float, h: float) -> float:
    """Validate the derived Omega_m (incl. the fixed fiducial neutrino density)."""
    if h <= 0.0:
        raise ValueError("h must be > 0 to compute Omega_m")
    Omega_m = (omega_cdm + omega_b + bao_core._OMEGA_NU_FID) / (h * h)
    if not (_OMEGA_M_MIN <= Omega_m <= _OMEGA_M_MAX):
        raise ValueError(
            f"unphysical Omega_m={Omega_m:.4f} outside "
            f"[{_OMEGA_M_MIN}, {_OMEGA_M_MAX}] "
            f"(omega_cdm={omega_cdm:.4f}, omega_b={omega_b:.5f}, h={h:.4f})"
        )
    return Omega_m


def _to_shapefit_cosmo_params(sample: Dict[str, float]) -> Dict[str, float]:
    """Convert an emulator prior sample to desilike/cosmoprimo cosmology params.

    Passes omega_cdm straight through (computing Omega_m = (omega_cdm+omega_b)/h^2
    instead would silently drop the neutrino density). w0/wa always map to
    w0_fld/wa_fld (NOT the historical 'w0_fde' typo in util.to_extractor_params,
    which cosmoprimo never accepted). Raises on Omega_m outside the physical
    domain (see _check_omega_m).
    """
    _check_omega_m(float(sample["omega_cdm"]), float(sample["omega_b"]),
                   float(sample["h"]))
    return {
        "omega_cdm": float(sample["omega_cdm"]),
        "omega_b": float(sample["omega_b"]),
        "h": float(sample["h"]),
        "logA": float(sample["ln10A_s"]),
        "n_s": float(sample["n_s"]),
        "w0_fld": float(sample.get("w0", PARAM_DEFAULTS["w0"])),
        "wa_fld": float(sample.get("wa", PARAM_DEFAULTS["wa"])),
    }


def _to_mean_extractor_params(sample: Dict[str, float]) -> Dict[str, float]:
    """Runtime params for ShapeFitPowerSpectrumExtractor's desilike pipeline.

    The pipeline's Cosmoprimo calculator exposes {h, Omega_m, omega_b, logA,
    n_s, w0_fld, wa_fld, ...} — not omega_cdm — so Omega_m must be assembled
    here. It includes the (fixed, DESI-fiducial m_ncdm=0.06) neutrino density:
    cosmoprimo recovers omega_cdm = Omega_m h^2 - omega_b - omega_ncdm, so
    omitting omega_ncdm (as the legacy util.to_extractor_params did) shifts
    omega_cdm by ~0.0006 relative to the covar path. This mapping keeps the
    mean and covar pipelines on the identical cosmology.
    """
    omega_cdm = float(sample["omega_cdm"])
    omega_b = float(sample["omega_b"])
    h = float(sample["h"])
    Omega_m = _check_omega_m(omega_cdm, omega_b, h)
    return {
        "h": h,
        "Omega_m": Omega_m,
        "omega_b": omega_b,
        "logA": float(sample["ln10A_s"]),
        "n_s": float(sample["n_s"]),
        "w0_fld": float(sample.get("w0", PARAM_DEFAULTS["w0"])),
        "wa_fld": float(sample.get("wa", PARAM_DEFAULTS["wa"])),
    }


# ===========================================================================
# Theory-dependent fiducial nuisances.
#
# Kaiser and REPT expose completely different parameter sets, so the fiducial
# `params` dict cannot be hardcoded. Dispatch is on the theory class rather
# than on an instance because params must exist before the observable is
# built. Unknown theories raise instead of silently under-parameterising --
# a missing nuisance would not error downstream, it would just produce a
# forecast that marginalises over less than it should, i.e. sigmas that are
# too tight in exactly the way that matters for experimental design.
# ===========================================================================
# desilike's REPT `tracer` preset selects (fsat, sigv), which set the width of
# the SN2 prior -- DESI's f_sat sigma_v^2 / nbar normalisation (Table 4). It
# accepts BGS/LRG/ELG/QSO only, so our MIX bin has to choose: LRG3_ELG1 maps to
# LRG because DESI's own 0.8-1.1 full-shape bin is LRG-only, which is the
# sample their prior was tuned against.
_REPT_TRACER_PRESET = {"BGS": "BGS", "LRG": "LRG", "ELG": "ELG",
                       "QSO": "QSO", "MIX": "LRG"}


def default_theory_kwargs(theory_cls, tracer_bin: str,
                          data_release: str = "dr1") -> Dict:
    """Theory kwargs when the caller passes none.

    Kaiser takes none. REPT needs prior_basis='physical' (so its nuisances are
    in DESI's units -- SN0 in 1/nbar, SN2 in f_sat sigma_v^2/nbar) and the
    per-tracer preset behind those units. Getting this from the tracer config
    rather than a caller argument keeps the generators, the regression harness
    and the validators on one definition.
    """
    if "Velocileptors" not in theory_cls.__name__:
        return {}
    ttype = str(get_tracer_config(tracer_bin, data_release=data_release)
               .get("tracer_type", "")).strip().upper()
    if ttype not in _REPT_TRACER_PRESET:
        raise ValueError(
            f"No REPT tracer preset for tracer_type {ttype!r} (bin "
            f"{tracer_bin!r}). Add one rather than defaulting: the preset sets "
            f"fsat/sigv, which set the SN2 prior width.")
    return {"prior_basis": "physical", "tracer": _REPT_TRACER_PRESET[ttype]}


def theory_fiducial_params(theory_cls, *, b1, sigma_fog, sigma8_z):
    """Fiducial nuisance values for the chosen theory.

    Kaiser : {b1, sn0, sigmaper, sigmapar} -- sigmapar carries the FoG
             dispersion alone and sigmaper is 0.
    REPT   : the 'physical' prior basis, b1p = (1 + b1_L) * sigma8(z) = b1_E *
             sigma8(z). Every other counterterm/stochastic parameter is left at
             its desilike prior centre, which is where DESI centres them too;
             they are floated and marginalised, which is the entire point of
             using REPT for a forecast.
    """
    name = theory_cls.__name__
    if "Kaiser" in name:
        return {"b1": float(b1), "sn0": 0.0,
                "sigmaper": 0.0, "sigmapar": float(sigma_fog)}
    if "Velocileptors" in name:
        return {"b1p": float(b1) * float(sigma8_z)}
    raise ValueError(
        f"No fiducial nuisance mapping for theory {name!r}. Add one rather "
        f"than falling back: an under-parameterised forecast produces sigmas "
        f"that are too tight, and nothing downstream will flag it.")


# ===========================================================================
# Loop-validity k_max.
#
# The fit range ends where one-loop perturbation theory stops being a
# correction. The breakdown is physical, not numerical: at high power (sigma8
# well above 1) and near-unity bias the REPT one-loop terms exceed the tree
# level, the monopole turns negative inside k < 0.2, and the windowed Gaussian
# covariance built from it is not positive definite -- so the labels had a
# hole there, and the theory was already unreliable well before the hole.
# Shortening k_max is what an analyst fitting such a universe would do; DESI's
# k_max = 0.2 is the value for sigma8 ~ 0.8.
#
# LOOP_TAU is the |P0_1loop / P0_tree| at which the loops stop being a
# correction. At the Planck fiducial the ratio peaks at 0.11-0.41 below
# k = 0.2 across the six tracers and the design N box, so the fiducial and
# almost all of the tempered priors keep k_max = 0.2 exactly.
#
# The fit does not simply stop where the ratio first reaches LOOP_TAU. Where
# the loops suppress P0, |ratio| is often a bowl that peaks near k ~ 0.15 and
# falls back; a first-crossing rule then jumps between the peak and 0.2 as the
# peak passes LOOP_TAU, stepping the labels by up to ~80% between neighboring
# cosmologies. Instead the fit range spends a budget (`loop_valid_kmax`):
#
#     int_{k_0}^{k*} [ (|ratio| / LOOP_TAU)**LOOP_POWER + eps ] dk = LOOP_BUDGET,
#     eps = LOOP_LINEAR_SHARE * LOOP_BUDGET / (0.2 - k_0).
#
# The integrand is positive, so k* moves continuously with the cosmology, and
# eps bounds how fast: |dk*/dln(loop amplitude)| <= LOOP_POWER * (0.2 - k_0) /
# LOOP_LINEAR_SHARE. LOOP_POWER makes bins under LOOP_TAU nearly free and bins
# over it expensive, so a ratio rising steadily through LOOP_TAU is cut just
# past its crossing; LOOP_BUDGET (four bins at |ratio| = LOOP_TAU) leaves the
# fiducial's peak of 0.41 untouched.
# ===========================================================================
LOOP_TAU = 0.5
LOOP_POWER = 8
LOOP_BUDGET = 0.02
LOOP_LINEAR_SHARE = 0.5
# Below three bins per multipole the Fisher has nothing to constrain; a
# sample whose budget runs out lower is built at the floor, where its errors
# are already effectively unconstrained (the sigma cap's regime).
KMAX_FLOOR = 0.035


def one_loop_over_tree(theory, eps: float = 1e-4) -> np.ndarray:
    """(P0 - P0_tree) / P0_tree on `theory.k`, for an evaluated REPT theory.

    The tree level is the same model at first order in the linear power: REPT
    run on eps * P_lin and divided by eps (the one-loop terms are quadratic in
    P_lin). The bias stays fixed because the physical-basis conversion reads
    sigma8 from the template, not from the scaled spectrum. velocileptors'
    own `one_loop=False` path does not run, which is why the scaling is used.

    Everything the evaluation touches is restored, including `theory.power`,
    so a caller that reads the theory afterwards sees the one-loop result.
    """
    params = dict(theory.runtime_info.input_values)
    P = np.array(theory.power, copy=True)
    pt = theory.pt
    tp = pt.template
    saved = {n: getattr(pt, n) for n in ("pt", "pktable", "sigma8", "fsigma8")
             if hasattr(pt, n)}
    pd0, pn0 = tp.pk_dd, tp.pknow_dd
    try:
        tp.pk_dd, tp.pknow_dd = pd0 * eps, pn0 * eps
        pt.calculate()
        theory.calculate(**params)
        T = np.array(theory.power, copy=True) / eps
    finally:
        tp.pk_dd, tp.pknow_dd = pd0, pn0
        for n, v in saved.items():
            setattr(pt, n, v)
        theory.power = P
    return (P[0] - T[0]) / T[0]


def loop_valid_kmax(k: np.ndarray, ratio: np.ndarray, tau: float = LOOP_TAU,
                    fit_kmin: float = _KLIM[0], kmax: float = _KLIM[1],
                    dk: float = _KLIM[2], floor: float = KMAX_FLOOR,
                    power: float = LOOP_POWER, budget: float = LOOP_BUDGET,
                    linear_share: float = LOOP_LINEAR_SHARE,
                    nsub: int = 64) -> float:
    """Continuous fit k_max: where the loop budget runs out (see LOOP_TAU).

    `k` are bin centers. |ratio| is interpolated linearly between the fit-bin
    centers, and k* solves int_{k_0}^{k*} [(|ratio|/tau)**power + eps] dk =
    budget, with k_0 the first fit center and eps = linear_share * budget /
    (kmax - k_0); the integral is a trapezoid sum on `nsub` points per bin.
    k_max = k* + dk/2, clamped to [floor, kmax], and `kmax` when the budget
    lasts past the last center. k_max is continuous in the ratio, so the
    labels, interpolated between the two whole-bin builds around it
    (`fourier_space.loop_valid_cov_phys`), are continuous in the cosmology.
    """
    k = np.asarray(k, dtype=float)
    a = np.abs(np.asarray(ratio, dtype=float))
    fit = (k >= fit_kmin - 1e-12) & (k <= kmax + 1e-12)
    kc, ac = k[fit], a[fit]
    eps = linear_share * budget / (kmax - kc[0])
    kk = np.linspace(kc[0], kc[-1], (kc.size - 1) * nsub + 1)
    y = (np.interp(kk, kc, ac) / tau) ** power + eps
    G = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(kk))])
    if G[-1] < budget:
        return float(kmax)
    i = int(np.searchsorted(G, budget))
    k_star = kk[i - 1] + (budget - G[i - 1]) / (G[i] - G[i - 1]) * (kk[i] - kk[i - 1])
    return float(min(max(k_star + dk / 2.0, floor), kmax))


# ===========================================================================
# Full-shape Fisher band kernel.
#
# The BAO pipeline weights the FKP V_eff band integral with the BAO Fisher
# kernel k^4 exp(-k^2 Sigma_silk^2) (wiggle-derivative envelope). Full shape
# has no such envelope: to leading order every mode in the fit band carries
# shape/growth information, and the Gaussian Fisher per log-k is just the
# mode count dF/dk ~ k^2 times the FKP weight. So the band weight is k^2
# over the fit range [0.02, 0.2].
# ===========================================================================
_FS_K_GRID = np.linspace(_KLIM[0], _KLIM[1], 100)
_FS_W_K2 = _FS_K_GRID**2
_FS_W_K2_NORM = float(np.trapezoid(_FS_W_K2, _FS_K_GRID))


def _fs_band_weight_sq(nbar_3d: float, P_gk: np.ndarray) -> float:
    """FS-Fisher-weighted <(nP/(1+nP))^2> for one redshift slice.

    P_gk is the galaxy power at k = _FS_K_GRID. Returned value in [0, 1] is
    the effective fraction of the shell volume contributing to the full-shape
    covariance at this slice. (Clone of bao_core._fkp_band_weight_sq with the
    FS kernel.)
    """
    nP = float(nbar_3d) * np.asarray(P_gk, dtype=np.float64)
    fkp_sq = (nP / (1.0 + nP)) ** 2
    return float(np.trapezoid(_FS_W_K2 * fkp_sq, _FS_K_GRID) / _FS_W_K2_NORM)


def _fs_compute_z_eff(
    tracer_bin: str,
    cosmo,
    fo,
    area_deg2: float,
    b1: float,
    n_tracers=None,
    data_release: str = "dr1",
) -> float:
    """Effective redshift from the n(z) slices.

    Dispatches on bao_core.Z_EFF_CONVENTION, so the FS and BAO pipelines
    cannot drift apart on this. Under the default ("desi_eq21") the FS-specific
    band averaging is irrelevant -- DESI 2024 III Eq. (2.1) weights by the
    squared weighted random density at a FIXED FKP pivot, not P(k) -- so this
    delegates and `fo`/`b1` go unused.

    Both DESI names are accepted so that a bao-side rename cannot silently drop
    the FS pipeline into the fallback below: an `== "desi_fkp"` test would go
    False the moment the default became "desi_eq21", and shapefit would revert
    to the 10.3%-error convention with nothing raising.

    The retained V_eff convention ("fisher_veff"), 10.3% off on QSO because it
    uses the z-DEPENDENT P_g(k,z) instead of the constant pivot:

    z_eff = sum_i z_i V_i_eff / sum_i V_i_eff with
    V_i_eff = V_i x <(n_i P_i(k)/(1+n_i P_i(k)))^2>_band, the FKP weight
    band-averaged over the FS kernel (clone of bao_core._compute_z_eff_from_nz
    but band-averaged instead of the single BAO pivot k=0.14).
    """
    if bao_core.Z_EFF_CONVENTION in ("desi_eq21", "desi_fkp"):
        return effective_redshift(tracer_bin, n_tracers=n_tracers,
                                  data_release=data_release)

    z_mid, z_edges, _frac, nbar_file = bao_core._load_nz_slice_fractions(
        tracer_bin, data_release=data_release)
    nbar_file = (np.asarray(nbar_file, dtype=np.float64)
                 * bao_core._nz_scale_factor(tracer_bin, n_tracers, data_release))
    if z_mid.size == 0:
        raise ValueError(f"No valid n(z) slices for tracer {tracer_bin}")

    z_lo = z_edges[:, 0]
    z_hi = z_edges[:, 1]
    sky_frac = float(area_deg2) / 41252.96
    V_bin = (4.0 / 3.0) * np.pi * (bao_core.comoving_volume_chi3(cosmo, z_hi)
                                   - bao_core.comoving_volume_chi3(cosmo, z_lo)) * sky_frac

    w_band = np.empty_like(z_mid, dtype=np.float64)
    for i, z in enumerate(z_mid):
        pk = bao_core._linear_pk_1d(fo, z=float(z))
        P_gk = float(b1) ** 2 * pk(_FS_K_GRID)
        w_band[i] = _fs_band_weight_sq(float(nbar_file[i]), P_gk)

    V_eff_per_slice = V_bin * w_band
    if V_eff_per_slice.sum() <= 0.0:
        # Degenerate FKP weights (e.g. nbar_file all zero); V-weighted fallback.
        return float(np.sum(V_bin * z_mid) / np.sum(V_bin))
    return float(np.sum(z_mid * V_eff_per_slice) / np.sum(V_eff_per_slice))


# ===========================================================================
# Likelihood builder
# ===========================================================================
def _wmatrix_out_grid(wmatrix):
    """(out-grid, flavour) for either window type, or (None, None).

    Two libraries reach this code and they name the output grid differently:
    pypower's WindowMatrix carries `xout`, a list with one array per multipole;
    the lsstypes one DESI ships in its systematic bundle carries `observable`,
    from which `.get(0).k` is the same thing. Reading only the first was what
    made every DESI-bundle window unusable.
    """
    xout = getattr(wmatrix, "xout", None)
    if xout is not None:
        return np.atleast_1d(np.asarray(xout[0], dtype=float)), "pypower"
    obs = getattr(wmatrix, "observable", None)
    if obs is not None and hasattr(obs, "get"):
        try:
            return np.atleast_1d(np.asarray(obs.get(0).k, dtype=float)), "lsstypes"
        except Exception:
            return None, None
    return None, None


def build_shapefit_likelihood(
    N_tracers: float,
    theta_cosmo: Dict[str, float],
    tracer_bin: str = "LRG2",
    zrange: Tuple[float, float] | None = None,
    z_eff: float | None = None,
    area: float | None = None,
    data_release: str = "dr1",
    resolution: int = 3,
    tracer_config: Dict[str, float] | None = None,
    klim_spec: Tuple[float, float, float] = _KLIM,
    ells: Tuple[int, ...] = _ELLS,
    theory_cls=REPTVelocileptorsTracerPowerSpectrumMultipoles,
    theory_kwargs: Dict | None = None,
    float_sigma_damp: bool = True,
    cov_override: np.ndarray | None = None,
    wmatrix=None,
    skip_kmin_guard: bool = False,
    windowed_cov: bool = False,
    kernel_kmin: float = 0.01,
    theory_error: bool = False,
    theory_error_kwargs: Dict | None = None,
    nuisance_fid: Dict[str, float] | None = None,
    cov_params: Dict[str, float] | None = None,
    allow_mixed_window: bool = False,
    coords: str = "theta",
) -> Dict:
    """Build the pre-recon full-shape Gaussian likelihood for one tracer bin.

    Mirrors bao_core.build_bao_likelihood minus every reconstruction step;
    the survey physics (HOD b1, n(z)-driven z_eff and FKP V_eff -> n_eff,
    SSC) is shared with the BAO pipeline, evaluated with the FS band kernel.

    Returns a dict with:
        likelihood   : ObservablesGaussianLikelihood
        template     : ShapeFitPowerSpectrumTemplate
        params       : fiducial {b1, sn0, sigmaper, sigmapar}
        observable   : TracerPowerSpectrumMultipolesObservable
        z_eff        : float
        f_sigmar_fid : float (template fiducial f·sigma_r; f_sigmar = df * this)
        m_fid        : float (template fiducial slope; m = m_fid + dm)
        cov_components : {"C_gauss", "C_SSC", "C_theory", "C_total"}

    `cov_params` evaluates the covariance's theory (Gaussian and SSC) at extra
    parameter values while the observable's data vector stays at `params` --
    used to build a truth's covariance in DESI-fiducial coordinates for the
    fixed-template analysis. Default None leaves every existing label
    path unchanged.

    `wmatrix` and `windowed_cov` must be set together or not at all; a half-set
    pair raises unless `allow_mixed_window=True`.

    `coords` picks the coordinates the data are forecast in (`COORDS`).
    'fiducial' needs the windowed cell (covariance and window together): the
    frozen kernels and the window are what it makes exact. Its q's are centred
    on q' (`coords_q`).

    The returned `to_mean` is the map from the Fisher's template parameters to
    the quantities the mean labels are in (`mean_convention`), which
    `fourier_space._sf_fisher_reduction` applies.

    `windowed_cov` replaces the unwindowed `ObservablesCovarianceMatrix`
    Gaussian with the windowed one built from thecov's cached survey kernels.
    It needs kernels on disk for this tracer at N=1.0 and the
    `kernel_kmin` grid -- they are a data dependency, ~7h of Perlmutter to
    regenerate, so this raises rather than silently falling back. Default False
    until the six production sets land; the numbers it changes are large
    (sigma drops ~30%, and sigma(m) is 12% higher than on the miscounted grid).
    """
    if coords not in COORDS:
        raise ValueError(f"coords={coords!r}; expected one of {COORDS}")
    if coords == "fiducial" and (not windowed_cov or wmatrix is None
                                 or cov_params is not None
                                 or cov_override is not None):
        # The unwindowed covariance is not fiducial geometry, and cov_params /
        # cov_override supply a covariance this build would not describe.
        raise ValueError(
            "coords='fiducial' needs windowed_cov=True with a wmatrix, and no "
            f"cov_params or cov_override (got windowed_cov={windowed_cov}, "
            f"wmatrix={'set' if wmatrix is not None else 'None'}, "
            f"cov_params={cov_params}, cov_override="
            f"{'set' if cov_override is not None else 'None'})")

    cfg = get_tracer_config(tracer_bin, data_release=data_release)
    if tracer_config is not None:
        cfg.update(tracer_config)
    if zrange is None:
        zrange = tuple(cfg["zrange"])

    tracer_type = str(cfg.get("tracer_type", "")).strip()
    if not tracer_type:
        raise ValueError(
            f"tracer_type missing from tracers.yaml entry for {tracer_bin!r}."
        )

    # Footprint: explicit override wins, else this TRACER's area. The area is
    # per tracer class, not per release -- priority and imaging vetoes remove
    # different sky from different samples (DESI 2024 II Table 2: BGS 7473,
    # LRG 5740, ELG 5924, QSO 7249 against a ~7500 nominal). Using 7500 for all
    # inflates V by 1.31x on LRG and 1.27x on ELG. Never a frozen default --
    # see util.tracer_area().
    area = float(area) if area is not None else tracer_area(tracer_bin, data_release)

    cosmo = get_cosmo(("DESI", dict(theta_cosmo)))
    fo = cosmo.get_fourier()

    if z_eff is None:
        # Under the production convention (desi_eq21) this is
        # util.effective_redshift: fiducial-frame tables only, so z_eff moves
        # with N_tracers and not with theta_cosmo; cosmo/fo/b1 are used
        # only by the retained "fisher_veff" convention.
        try:
            z_eff = _fs_compute_z_eff(
                tracer_bin=tracer_bin,
                cosmo=cosmo,
                fo=fo,
                area_deg2=float(area),
                b1=float(cfg.get("bias_recon", 2.0)),
                # z_eff moves with the sample size -- the FKP weight is not
                # linear in n̄, so alpha does not cancel (bao_core
                # util.effective_redshift), up to 1.22% across the emulator box
                # on LRG3. Must match what the BAO pipeline does, or the two
                # derive different z_eff for the same tracer and N.
                n_tracers=float(N_tracers),
                data_release=data_release,
            )
        except (FileNotFoundError, ValueError):
            z_eff = float(cfg["z_eff"])

    z = z_eff

    # ------------------------------------------------------------------
    # FKP effective volume -> effective density (FS band kernel).
    # Per-slice nbar (cosmology-dependent via V_bin) drives per-slice HOD
    # b1(z_i); FKP^2 is band-averaged with the FS kernel; the Brent
    # root-find maps V_eff/V_shell back onto a single n_eff at z_eff.
    # Verbatim pattern from bao/core.py (V_eff block), FS kernel swapped in.
    # ------------------------------------------------------------------
    nbar_3d_eff: Optional[float] = None
    v_shell_for_footprint: Optional[float] = None
    try:
        z_mid_slice, z_edges_slice, frac_slice, _ = bao_core._load_nz_slice_fractions(
            tracer_bin, data_release=data_release
        )
    except FileNotFoundError as exc:
        print(f"[veff] {tracer_bin}: nz slices missing -- using V_shell. ({exc})")
    else:
        z_lo = z_edges_slice[:, 0]
        z_hi = z_edges_slice[:, 1]
        sky_frac = float(area) / 41252.96
        V_bin_slice = (4.0 / 3.0) * np.pi * (bao_core.comoving_volume_chi3(cosmo, z_hi)
                                             - bao_core.comoving_volume_chi3(cosmo, z_lo)) * sky_frac
        # DESI's NX where the bin is single-tracer, N*frac/V otherwise, so the
        # covariance and z_eff describe the same sample.
        # Sampled cosmology passed for the fiducial-frame conversion --
        # same reasoning as the BAO Fourier path.
        nbar_slice, _nbar_src = bao_core.cov_nbar_per_slice(
            tracer_bin, frac_slice, V_bin_slice, float(N_tracers),
            data_release=data_release, cosmo=cosmo)
        if not str(_nbar_src).startswith("NX"):
            print(f"WARNING {tracer_bin}: covariance density fell back to "
                  f"'{_nbar_src}' instead of DESI NX.",
                  file=sys.stderr, flush=True)

        fkp_wsq_list = []
        for zi, ni in zip(z_mid_slice, nbar_slice):
            if ni <= 0:
                fkp_wsq_list.append(0.0)
                continue
            b1_i, _logMcut_i, _sv2_i, _fsat_i = bao_core._hod_halo_props(
                nbar_comoving=float(ni), z=float(zi), cosmo=cosmo, fo=fo,
                tracer_type=tracer_type,
            )
            s8_d = max(float(fo.sigma8_z(zi, of="delta_cb")), 1.0e-30)
            f_z = float(fo.sigma8_z(zi, of="theta_cb")) / s8_d
            beta = f_z / max(b1_i, 1.0e-30)
            kaiser = 1.0 + 2.0 / 3.0 * beta + beta * beta / 5.0
            P_gk = (b1_i**2) * np.asarray(
                bao_core._linear_pk_1d(fo, z=float(zi))(_FS_K_GRID)) * kaiser
            fkp_wsq_list.append(_fs_band_weight_sq(float(ni), P_gk))
        fkp_wsq_per_bin = np.asarray(fkp_wsq_list, dtype=np.float64)

        v_eff, v_shell = bao_core._compute_v_eff_fkp(
            cosmo=cosmo, area_deg2=area, tracer_bin=tracer_bin,
            fkp_weight_sq_per_bin=fkp_wsq_per_bin, data_release=data_release,
        )
        v_shell_for_footprint = float(v_shell) if v_shell > 0 else None

        fkp_w2_avg = float(v_eff) / float(v_shell) if v_shell > 0 else 0.0
        if fkp_w2_avg > 0:
            idx_eff = int(np.argmin(np.abs(np.asarray(z_mid_slice) - z)))
            n_at_zeff = float(nbar_slice[idx_eff])
            if n_at_zeff > 0:
                b1_eff_z, _, _, _ = bao_core._hod_halo_props(
                    nbar_comoving=n_at_zeff,
                    z=float(z_mid_slice[idx_eff]),
                    cosmo=cosmo, fo=fo,
                    tracer_type=tracer_type,
                )
            else:
                b1_eff_z = 1.0
            s8d_eff = max(float(fo.sigma8_z(z, of="delta_cb")), 1.0e-30)
            f_eff = float(fo.sigma8_z(z, of="theta_cb")) / s8d_eff
            beta_eff = f_eff / max(b1_eff_z, 1.0e-30)
            kaiser_eff = 1.0 + 2.0 / 3.0 * beta_eff + beta_eff * beta_eff / 5.0
            P_g_zeff = (b1_eff_z**2) * kaiser_eff * np.asarray(
                bao_core._linear_pk_1d(fo, z=z)(_FS_K_GRID))

            def _band_minus_target(n_test: float) -> float:
                return _fs_band_weight_sq(float(n_test), P_g_zeff) - fkp_w2_avg

            n_lo = 1.0e-12
            n_hi = 1.0
            for _ in range(60):
                if _band_minus_target(n_hi) > 0:
                    break
                n_hi *= 10.0
            else:
                n_hi = 1.0e12
            try:
                nbar_3d_eff = float(brentq(
                    _band_minus_target, n_lo, n_hi, xtol=1.0e-14, rtol=1.0e-8,
                ))
            except ValueError:
                nbar_3d_eff = None

    # ------------------------------------------------------------------
    # Growth
    # ------------------------------------------------------------------
    sigma8_delta = float(fo.sigma8_z(z, of="delta_cb"))
    sigma8_theta = float(fo.sigma8_z(z, of="theta_cb"))
    if sigma8_delta <= 0:
        raise ValueError(f"sigma8_delta <= 0 at z={z:.3f}: {sigma8_delta}")
    f = sigma8_theta / sigma8_delta

    # ------------------------------------------------------------------
    # Survey geometry (area = effective post-mask area; N_tracers = final
    # usable catalog size — same conventions as the BAO pipeline).
    # ------------------------------------------------------------------
    nbar_ang = N_tracers / area
    # The shell volume, from the same function as bao. It replaces a
    # `CutskyFootprint` built only to read `.volume`: the same float, since this
    # analysis samples no Omega_k.
    v_survey = bao_core.comoving_shell_volume(cosmo, zrange, area)
    nbar_comoving = float(N_tracers) / v_survey

    # ------------------------------------------------------------------
    # Pre-recon damping fiducials + HOD nuisances.
    # ------------------------------------------------------------------
    pk_lin_1d = bao_core._linear_pk_1d(fo, z=z)
    sv2_1loop, sv2_1loop_dot, sv2_1loop_ddot = bao_core._sigma_v_sq_1loop_rsd(pk_lin_1d)
    sigma_perp_pre, sigma_par_pre = bao_core._sigma_nl_pre_from_pk(
        pk_lin_1d,
        f=f,
        sv2_1loop=sv2_1loop,
        sv2_1loop_dot=sv2_1loop_dot,
        sv2_1loop_ddot=sv2_1loop_ddot,
    )

    b1, log_M_cut, sigma_v_sq_eff, _f_sat = bao_core._hod_halo_props(
        nbar_comoving=nbar_comoving,
        z=z,
        cosmo=cosmo,
        fo=fo,
        tracer_type=tracer_type,
    )

    # Interloper contamination: b1_obs = (1 - f_int) * b1_true (see
    # bao_core._get_standard_tracer_bao_params for provenance).
    f_int = float(cfg.get("f_interloper", 0.0))
    if not 0.0 <= f_int < 1.0:
        raise ValueError(f"f_interloper must be in [0, 1), got {f_int}")
    b1 = b1 * (1.0 - f_int)

    # Redshift-measurement error adds to the satellite-virial dispersion in
    # quadrature (no f_sat prefactor — every galaxy carries it).
    z_err_kms = float(cfg.get("z_error_kms", 0.0))
    sigma_v_sq_total = sigma_v_sq_eff + z_err_kms * z_err_kms
    sigma_fog = bao_core._sigma_fog_from_sigma_v_sq(sigma_v_sq_total, z=z, cosmo=cosmo)

    # Kaiser's damping is a Gaussian
    #   exp(-k^2 (sigmapar^2 mu^2 + sigmaper^2 (1 - mu^2)) / 2)
    # applied by desilike to the ENTIRE pktable, not to the wiggle component
    # (full_shape.py:492-497 — contrast bao.py:126,138, where the identical
    # algebra multiplies only the oscillatory part). Two consequences fix the
    # parameters we may pass:
    #
    #   sigmapar = sigma_fog ALONE. The pre-recon BAO scales (Sigma_par,
    #     Sigma_perp) describe smearing of the BAO *feature* by large-scale
    #     displacements; feeding them here suppresses the broadband instead.
    #     The original build added sigma_fog to Sigma_par in quadrature, giving
    #     sigma_par = 8.18 Mpc/h for LRG2 — enough to drive P2 NEGATIVE above
    #     k ~ 0.155 where DESI measures +2000, and P0 34% low at k = 0.18
    #     against DESI's measured spectra.
    #   sigmaper = 0. Finger-of-God suppression is purely line-of-sight. A
    #     transverse Gaussian damps the monopole isotropically for no physical
    #     reason; Sigma_perp = 4.28 Mpc/h was doing exactly that.
    #
    # Sigma_par/Sigma_perp are still computed above: they remain meaningful as
    # diagnostics and are recorded in the footprint attrs. They simply do not
    # belong in a full-shape broadband damping.
    #
    # Not modelled, and deliberately so: BAO smearing itself. It is an
    # IR-resummation effect that belongs inside the theory (REPT provides it),
    # and this template hands Kaiser the full linear pk_dd with no wiggle-only
    # damping available. sigma(qiso) is therefore somewhat optimistic in the
    # Kaiser path, since the BAO feature is sharper than reality.
    params = theory_fiducial_params(
        theory_cls, b1=b1, sigma_fog=sigma_fog, sigma8_z=sigma8_delta)
    _nuisance_fid = dict(nuisance_fid) if nuisance_fid else None

    # Survey-window kmin guard (same approximation as the BAO pipeline; at
    # DESI volumes this leaves the fit kmin untouched).
    L_survey = v_survey ** (1 / 3)
    kmin_window = 2.0 * np.pi / L_survey
    kmin_eff = max(float(klim_spec[0]), kmin_window)
    if skip_kmin_guard:
        # Only for building an auxiliary covariance on a prescribed k-grid (the
        # window's theory grid starts at k=0.001, below the guard). Never for a
        # fit range.
        kmin_eff = float(klim_spec[0])

    # ------------------------------------------------------------------
    # ShapeFit template + full-shape theory
    # ------------------------------------------------------------------
    # with_now: 'peakaverage' repo-wide. Two things force this.
    #
    #   1. Under REPT (the production default) this argument is INERT.
    #      REPTVelocileptorsPowerSpectrumMultipoles.initialize does
    #      `self.template.init.update(with_now='peakaverage')` UNCONDITIONALLY
    #      (desilike full_shape.py:1416) -- an .update(), not the
    #      .setdefault(..., if_none=True) that bao.py:81 uses, so it overwrites
    #      whatever is passed here. Same in FOLPSAX (2310) and PyBird with
    #      nnlo counterterms (1688, 1953). Measured on the production object:
    #      REPT -> peakaverage, Kaiser -> whatever is set here.
    #   2. DESI's full-shape baseline IS desilike REPT, so their fit template
    #      was forced the same way. peakaverage is what they ran.
    #
    # Setting it explicitly therefore leaves production numbers bit-identical
    # on the REPT path; it makes Kaiser agree with
    # REPT so that Kaiser-vs-REPT deltas measure the THEORY MODEL and not a
    # silent de-wiggling swap on top of it.
    #
    # The same Cosmology instance as above, not the ("DESI", theta) tuple:
    # desilike re-runs a template's initialize() each time a theory
    # adopts it, and a tuple builds a fresh Cosmology -- and a fresh CLASS run
    # -- every time. An instance carries its computed engine.
    template = ShapeFitPowerSpectrumTemplate(
        z=z,
        fiducial=cosmo,
        apmode="qisoqap",
        with_now="peakaverage",
    )

    # The template stays theta's. In fiducial coordinates the data are theta's
    # field as DESI lays it out, which is the model at the AP dilation q', so
    # the q's are centred there: the data vector, the covariance's theory and
    # the Fisher are all evaluated at q'.
    coords_q = None
    if coords == "fiducial":
        coords_q = fiducial_dilation(cosmo, z)
        params.update(coords_q)

    # Merge the EFT nuisance fiducials HERE, not where `params` is first
    # built: for REPT `theory_fiducial_params` returns {b1p} alone -- every
    # counterterm and stochastic term is left at its desilike prior centre and
    # never named -- so the names can only be validated against the theory.
    #
    # `params` then feeds BOTH the synthetic data vector (`data=params`) and
    # `_theory_ext`, whose power builds C_gauss, so this reaches the derivatives
    # AND the covariance. Setting the values on `likelihood.all_params` after
    # the build moves only the derivatives, because C_gauss already exists by
    # then -- a trap that silently makes a "derivatives only" and a "both
    # channels" comparison byte-identical.
    theory = theory_cls(template=template,
                        **(theory_kwargs if theory_kwargs is not None
                           else default_theory_kwargs(theory_cls, tracer_bin)))

    if _nuisance_fid:
        _tnames = {str(p) for p in theory.all_params}
        _unknown = set(_nuisance_fid) - _tnames
        if _unknown:
            raise ValueError(
                f"nuisance_fid names not in the theory's parameters: "
                f"{sorted(_unknown)}; have {sorted(_tnames)}")
        params = {**params, **{k: float(v) for k, v in _nuisance_fid.items()}}

    # `wmatrix` and `windowed_cov` must move TOGETHER, and this function
    # REFUSES the half-set combinations rather than building them silently,
    # as bao/core.py does. The Fisher is F = D^T C^-1 D and needs D and C to
    # describe the SAME observable; either half alone is a mismatched object,
    # biased in a known direction, and the covariance-only corner is the
    # WORST of the four (D_J 1.572, against 1.448 with no window at all).
    #
    # `allow_mixed_window=True` is the deliberate opt-in, and exists for exactly
    # one caller: the window crossing in comparison_plots, whose `windowed` and `conv_only`
    # series ARE those corners. They measure the size of the mistake; they are
    # not forecasts anyone can quote.
    # `cov_override` is exempt: the override IS the covariance, so our own
    # windowed_cov says nothing about what it describes. DESI's bundle
    # covariance paired with that bundle's rotated window is exactly
    # this case and is the RIGHT pairing; whether an external covariance matches
    # the derivatives is the caller's assertion, and nothing here can check it.
    if (not allow_mixed_window) and cov_override is None \
            and bool(wmatrix is not None) != bool(windowed_cov):
        raise ValueError(
            "wmatrix and windowed_cov must be set together: "
            f"wmatrix={'set' if wmatrix is not None else 'None'}, "
            f"windowed_cov={windowed_cov}. Either alone pairs a covariance with "
            "derivatives describing a DIFFERENT observable (the "
            "covariance-only cell scores D_J 1.572 against 0.828 for the pair). "
            "For the production cell use fourier_space.build_prod_likelihood, which "
            "resolves the window for you; to build a corner of the window crossing "
            "on purpose, pass allow_mixed_window=True.")

    klim = {int(ell): [kmin_eff, float(klim_spec[1]), float(klim_spec[2])]
            for ell in ells}
    # wmatrix: DESI's survey window, as an lsstypes.WindowMatrix (a bundle path
    # also works but loads the whole GaussianLikelihood, which desilike then
    # rejects -- pass the matrix). Default None keeps the pipeline windowless,
    # which is what every Fourier path in this repo has always been
    # (bao/core.py:1625 calls its kmin guard "a simplified approximation to the
    # full DESI window-function"). Supplying one makes desilike evaluate the
    # theory on the window's own k-grid and convolve it down to the fit bins.
    #
    # Two things to know before using this.
    #
    # 1. The DR1 full-shape bundles ship the ROTATED window. Its theory axis is
    #    the P0/P2/P4 spectrum block (3 x 349) PLUS two "rotation" and one
    #    "photo" nuisance-template columns, i.e. an ObservableTree, and
    #    desilike's WindowedPowerSpectrumMultipoles wants a plain poles->poles
    #    matrix (it reads wmatrix.theory.ells, which a tree has no attribute
    #    for -- the "lsstypes 1.1.0 vs desilike" AttributeError). Select the
    #    spectrum block on both axes first:
    #        W = (bundle.window.at.theory.get(observables='spectrum')
    #                          .at.observable.get(observables='spectrum'))
    #    That drops the 3 systematic-template columns DESI marginalizes over,
    #    so the resulting Fisher is mildly optimistic on that account.
    #
    # 2. desilike's covariance does NOT follow the window. `ObservablesCovariance
    #    Matrix` has no window handling at all (grep wmatrix/window in
    #    observables/galaxy_clustering/covariance.py: no hits), so it returns the
    #    unconvolved Gaussian regardless. Passing `wmatrix` alone therefore gives
    #    SMOOTHED DERIVATIVES AND AN UNSMOOTHED COVARIANCE -- it double-counts the
    #    window's information loss and inflates sigma (LRG2: 1.38x qiso, 1.30x
    #    qap). Do not read those sigmas as "the windowed answer".
    #
    # WHAT THIS FUNCTION DOES INSTEAD (`windowed_cov=True`, the branch below):
    # the Gaussian covariance is built from thecov's survey kernels (Wadekar &
    # Scoccimarro 2019) on the randoms, and the derivatives are convolved. Both
    # halves or neither -- `--windowed` ALONE, bare derivatives against a
    # windowed covariance, is the WORST corner (D_J 1.572) against 0.828 for
    # the pair. `windowed_cov` defaults to False here; the generator's
    # `--windowed` selects it.
    #
    # `C_obs = M C_kin M^T` -- post-multiplying the unwindowed covariance by the
    # window -- is NOT a cheaper version of this. It is the wrong object, the
    # double convolution: it moves the P0 nearest-neighbour
    # correlation 0.059 -> 0.063 where DESI's is 0.666, while an actual windowed
    # Gaussian reaches 0.529 against DESI's 0.550 (LRG1), and all six tracers to
    # within 3-14%.
    #
    # So the window is NOT a no-op: 1.7-3.8x on the covariance diagonal,
    # monotonic in nbar*P0, ~30% in sigma. C_SSC is omitted on this path -- once
    # the Gaussian is windowed the same rank-one term is 0.357 of it against
    # DESI's 0.093, 5x too heavy; see the `if not windowed_cov:` guard
    # below. The kernels stay frozen at the fiducial with both cosmology tiers
    # gated; what that approximation costs is measured (frozen_kernel_check.py),
    # not assumed.
    #
    # The window's OUT grid must equal the fit grid bin for bin. A caller builds
    # the wmatrix BEFORE this function exists to define that grid
    # (window_matrix.fit_wmatrix), so the two carry independent copies of
    # (kmin_eff, kmax, dk) -- and a mismatch does NOT raise anywhere downstream:
    # it convolves onto the wrong k and silently rescales sigma. Check it here,
    # the one place that holds both. Same guard as bao/core.py's.
    #
    # The ARM is guarded above, not here: a half-set pair raises unless
    # the caller opts in, so by this point the two either agree or the caller
    # has said it wants a corner of the window crossing.
    if wmatrix is not None and not isinstance(wmatrix, (str, Path)):
        _xout, _kind = _wmatrix_out_grid(wmatrix)
        _kfit = np.arange(kmin_eff + float(klim_spec[2]) / 2.0,
                          float(klim_spec[1]), float(klim_spec[2]))
        if _xout is None:
            raise ValueError(
                f"wmatrix out-grid is unreadable: got "
                f"{type(wmatrix).__name__}, which exposes neither pypower's "
                f"xout[0] nor lsstypes' observable.get(0).k.")
        # Bin for bin, but NOT to floating-point equality. DESI's bundle window
        # reports the PAIR-WEIGHTED effective k of each bin, ours the nominal
        # centre; on LRG1 the same 36 bins differ by up to 1.9e-4, a fifth of a
        # percent of dk. An atol of 1e-9 read that convention difference as a
        # grid mismatch and rejected every bundle window (the `bundle_rot` and
        # `bundle_full` series, dead from 2026-09-02 to 2026-09-08). Half a bin
        # is the tolerance that means what the guard is for: it still catches a
        # window built on a different (kmin_eff, kmax, dk), which shifts by a
        # whole bin or changes their number, and it no longer cares which k a
        # bin is labelled by.
        _tol = float(klim_spec[2]) / 2.0
        if _xout.shape != _kfit.shape or not np.allclose(_xout, _kfit, atol=_tol):
            raise ValueError(
                f"wmatrix out-grid does not match the fit grid: window has "
                f"{_xout.shape[0]} bins ({_xout[0]:.4f}..{_xout[-1]:.4f}), fit "
                f"has {_kfit.shape[0]} ({_kfit[0]:.4f}..{_kfit[-1]:.4f}), "
                f"tolerance {_tol:g} (half a bin). Build it with "
                f"window_matrix.fit_wmatrix(tracer, fit_kmin="
                f"{kmin_eff:g}, kmax={float(klim_spec[1]):g}) so both sides come "
                f"from the same (kmin_eff, kmax, dk).")

    obs_kwargs = {}
    if wmatrix is not None:
        obs_kwargs["wmatrix"] = str(wmatrix) if isinstance(wmatrix, (str, Path)) else wmatrix
    observable = TracerPowerSpectrumMultipolesObservable(
        data=params,
        klim=klim,
        theory=theory,
        **obs_kwargs,
    )

    # `cov_params` (default none) evaluates the COVARIANCE's theory at extra
    # parameter values -- the AP remap of a truth into DESI's fiducial frame
    # -- matching bao/core.py's argument of the same name. It never
    # touches the observable's data vector, which stays at `params`.
    _cov_params = {**params, **(cov_params or {})}

    # ------------------------------------------------------------------
    # Survey window. ObservablesCovarianceMatrix has none (see the note above),
    # and that omission costs 1.7-4.2x on the diagonal, monotonic in n̄P₀
    # (1.0-1.4x in sigma) -- the unwindowed covariance is that much TOO LARGE,
    # not too small. The direction is easy to invert, and getting it backwards makes
    # the no-window series look like a better match to DESI than it is. Substituting the windowed construction built from thecov's survey
    # kernels takes the per-tracer spread against DESI from x3.48 to x1.51 and
    # reproduces DESI's nearest-neighbour correlation to 3-14% where ours has
    # essentially none.
    #
    # The theory is evaluated on the KERNEL grid, which extends two bins below
    # the fit range (thecov miscounts the first bin of its own
    # enumeration, so the kernels are built lower and the fit bins sliced out).
    # A second theory instance is used rather than reusing the observable's,
    # because the observable is defined on the fit grid and must stay there --
    # it is DESI's data vector. The extra evaluation is cheap next to the
    # covariance assembly, which is itself 0.14 s once the geometry is cached.
    loop_over_tree = None
    if windowed_cov:
        from tracer_forecast_emulator.bao import windowed_cov as _wc
        _dk = float(klim_spec[2])
        # The frozen kernels exist on the production grid only (kmax = _KLIM[1]).
        # A shorter fit range -- the loop-validity k_max, see
        # `loop_valid_kmax` -- is built on that grid and sliced to its bins.
        # The slice is exact: each covariance element depends on the theory at
        # its own two bins only, so the theory above the fit range never
        # reaches the kept block.
        _kern_kmax = max(float(klim_spec[1]), float(_KLIM[1]))
        _k_ext = np.arange(kernel_kmin + _dk / 2.0, _kern_kmax, _dk)
        # ells=(0,2,4): the Gaussian covariance of P0 and P2 couples to P4, so
        # the MODEL always supplies three multipoles regardless of how many are
        # observed.
        _theory_ext = theory_cls(
            template=template, k=_k_ext, ells=(0, 2, 4),
            **(theory_kwargs if theory_kwargs is not None
               else default_theory_kwargs(theory_cls, tracer_bin)))
        # `cov_params` folded in HERE, before the likelihood exists: evaluating
        # any calculator of this pipeline afterwards re-roots it.
        _theory_ext(**{k: v for k, v in _cov_params.items()
                       if k in {str(p) for p in _theory_ext.all_params}})
        # n_factor is the design point's density relative to DR1. Hardcoding
        # 1.0 here would freeze thecov's I integrals at DR1 density at EVERY
        # design point, so the covariance would carry DR1's shot noise across
        # the whole N axis: -67% in sigma for QSO at its
        # sparse edge. windowed_gaussian_cov rescales the shot-noise blocks of
        # the frozen kernels to this density instead.
        C_gauss_arr = _wc.windowed_gaussian_cov(
            tracer_bin, np.asarray(_theory_ext.power), tuple(int(e) for e in ells),
            fit_kmin=kmin_eff, kmax=_kern_kmax, dk=_dk,
            kernel_kmin=kernel_kmin,
            n_factor=bao_core._nz_scale_factor(tracer_bin, float(N_tracers),
                                               data_release),
            # 🔴 GATED OFF. Passing `cosmo=cosmo` here is the density Tier 1:
            # it folds dV_fid/dV_new(z) into the shot-noise block rescale, so the
            # frozen kernels at least carry the right comoving DENSITY at a
            # non-fiducial design point. Measured against kernels actually built
            # at that cosmology (LRG2), it makes the answer WORSE:
            #
            #     Omega_m       frozen        frozen + Tier 1   (sigma / true)
            #        0.20     1.07-1.10          1.09-1.17
            #        0.50     0.88-0.92          0.82-0.90
            #
            # A larger volume does two OPPOSING things to sigma -- more modes
            # (cosmic variance down) and lower n-bar (shot noise up). The frozen
            # kernels miss both and they partially cancel; correcting only the
            # shot-noise half breaks the cancellation.
            #
            # The code and its tests stay -- Tier 1 is correct in isolation and
            # is needed the moment the cosmic-variance half exists (a scalar
            # sqrt(V) rescale on blocks 0-8 captures most of it). Re-enable ONLY together with that, and only after
            # re-measuring against the same true-Omega_m kernels.
            )
        if float(klim_spec[1]) < _kern_kmax:
            _n_all = len(np.arange(kmin_eff + _dk / 2.0, _kern_kmax, _dk))
            _n_fit = len(np.arange(kmin_eff + _dk / 2.0, float(klim_spec[1]), _dk))
            _idx = np.concatenate([np.arange(_n_fit) + b * _n_all
                                   for b in range(len(ells))])
            C_gauss_arr = C_gauss_arr[np.ix_(_idx, _idx)]
        # The one-loop share of the covariance's monopole, which sets the
        # loop-validity k_max (`loop_valid_kmax`). Computed after C_gauss so
        # nothing it touches can reach this build's covariance or likelihood.
        if "Velocileptors" in theory_cls.__name__:
            _r0 = one_loop_over_tree(_theory_ext)
            _fit = _k_ext >= kmin_eff - 1e-12
            loop_over_tree = (_k_ext[_fit], _r0[_fit])
    else:
        # The unwindowed Gaussian, built only on this branch. Same structure as
        # bao's builder.
        #
        # It is NOT inert on the windowed path. Evaluating it re-initialises
        # `theory` onto desilike's covariance grid, and `template` (shared with
        # the windowed branch's `_theory_ext`) follows: its kmin goes 2.5e-4 ->
        # 5e-5, which moves the windowed labels by up to 2e-4 in sigma. Do not
        # reintroduce a covariance evaluation ahead of the windowed branch
        # without the regression harness.
        #
        # Footprint with the V_eff-matched effective density injected. The
        # footprint takes a SIZE and a VOLUME and recovers nbar_3d = size/volume,
        # so size = n_eff * V_shell (written as angular density * area) lands
        # nbar_3d at n_eff while footprint.volume stays the shell volume.
        nbar_for_footprint = nbar_ang
        if (nbar_3d_eff is not None and v_shell_for_footprint is not None
                and float(area) > 0):
            nbar_for_footprint = (
                float(nbar_3d_eff) * float(v_shell_for_footprint) / float(area)
            )

        # desilike's `BaseFootprint` with the volume passed in, as bao does:
        # volume and shot noise are all its covariance reads from a footprint, and
        # both are the same floats `CutskyFootprint` gave (size = area * angular
        # density is how `CutskyFootprint.size` computes it).
        footprint = BaseFootprint(
            size=float(area) * float(nbar_for_footprint),
            volume=v_survey,
            attrs={
                "tracer_bin": tracer_bin,
                "nbar_comoving": nbar_comoving,
                "f_cosmo": f,
                "sigmaper_pre": sigma_perp_pre,
                "sigmapar_pre": sigma_par_pre,
                "sigma_fog": sigma_fog,
            },
        )

        # Gaussian covariance. theories= is passed explicitly: with a template-based
        # full-shape chain the auto-detection walk can pick the wrong calculator.
        covariance = ObservablesCovarianceMatrix(
            observable,
            footprints=footprint,
            theories=[theory],
            resolution=resolution,
        )
        C_gauss_arr = bao_core._cov_to_array(covariance(**_cov_params))

    C_full = C_gauss_arr.copy()
    cov_components: Dict[str, np.ndarray] = {"C_gauss": C_gauss_arr}

    # ------------------------------------------------------------------
    # Non-Gaussian addition: SSC only (the shifted-random shot boost is a
    # reconstruction-only term and does not exist pre-recon).
    # ------------------------------------------------------------------
    ell_tuple = tuple(int(ell) for ell in observable.ells)
    k_centers = np.asarray(observable.k[0], dtype=np.float64)
    V_survey = v_survey

    observable(**_cov_params)
    # Take the multipoles off the OBSERVABLE, not the theory calculator. With a
    # wmatrix the theory lives on the window's own k-grid (349 points per ell
    # for the DR1 bundles) while the observable is the 36-bin convolved vector,
    # and the SSC response has to be built on the same grid as C_gauss. Without
    # a wmatrix flattheory is the theory evaluated on the observable bins, so
    # this is a no-op (checked bit-exact against observable.theory on LRG2).
    pk_multipoles = np.asarray(
        observable.flattheory, dtype=np.float64
    ).reshape(len(ell_tuple), -1)

    # NOT added on the windowed path. `_ssc_cov` is an unwindowed
    # construction -- sigma_b^2 R R^T with R from the unconvolved theory -- and
    # its relative weight is set by whatever Gaussian it sits on. Against the
    # UNWINDOWED Gaussian it is 9.3% (LRG1), a sensible correction. Against the
    # windowed one, which is 3.8x smaller, the SAME term is 35.7% where DESI's
    # covariance implies at most ~6.8% -- so it is ~5x too large there, and it
    # shows: the data covariance goes 0.936 -> 1.289 of DESI and the
    # nearest-neighbour correlation 0.531 -> 0.601 against DESI's 0.550.
    #
    # It buys nothing to compensate. C_SSC is RANK ONE and broadband, so the
    # Schur marginalisation over the 11 nuisances -- sn0p, alpha0p, alpha2p
    # among them -- absorbs almost all of it. Measured on LRG1, dropping it
    # moves the four targets by 0.2%: sigma(qiso)/DESI 1.058 -> 1.056, the other
    # three unchanged to three decimals.
    #
    # So on the windowed path we omit a term we know is 5x wrong, gain a much
    # better data covariance, and lose nothing in the labels. The remaining
    # deficit (0.936, i.e. ~7% low) is the unmodelled non-Gaussian + SSC budget,
    # far smaller than the 0.66-0.88 already accepted for BAO config space,
    # where no analytic non-Gaussian term is used. The legacy unwindowed path is untouched.
    if not windowed_cov:
        sigma_b_sq = bao_core._sigma_b_sq(cosmo, fo, z, V_survey)
        C_ssc = bao_core._ssc_cov(
            k_centers=k_centers,
            ells=ell_tuple,
            pk_multipoles=pk_multipoles,
            sigma_b_sq=sigma_b_sq,
        )
        if C_ssc.shape == C_full.shape:
            C_full += C_ssc
            cov_components["C_SSC"] = np.array(C_ssc, copy=True)

    # THEORY ERROR. The systematic layer DESI fold into their covariance
    # has three parts; this is the one that is derivable without any DESI
    # product -- the error from truncating the perturbation theory at one loop,
    # via Baldauf+16's theoretical-error formalism. k_NL comes from the LINEAR
    # power at this redshift, so unlike a fixed k_NL the term varies across
    # the design box, which is the whole reason to prefer it.
    #
    # Off by default: it changes the labels, so v4 turns it on deliberately.
    # See theory_error.py for why none of k_NL/p/dk_corr may be tuned.
    if theory_error:
        from tracer_forecast_emulator.shapefit import theory_error as te
        kw = dict(theory_error_kwargs or {})
        k_nl = kw.pop("k_nl", None)
        if k_nl is None:
            k_nl = te.k_nonlinear(pk_lin_1d)
        C_th = te.theory_error_cov(k_centers, pk_multipoles, k_nl,
                                   kw.pop("k_nl_ref", te._KNL_REF), **kw)
        if C_th.shape != C_full.shape:
            raise ValueError(
                f"theory-error covariance {C_th.shape} != observable "
                f"covariance {C_full.shape}")
        C_full += C_th
        cov_components["C_theory"] = np.array(C_th, copy=True)
        cov_components["k_nl"] = float(k_nl)

    # Validation hook: substitute an externally-supplied covariance (e.g. DESI's
    # own EZmock covariance) for our analytic one, holding the theory, the
    # derivatives and the marginalization fixed. That isolates how much of any
    # sigma difference is the covariance rather than the model — see
    # compare_to_desi.py. Never used by the generators (default None).
    if cov_override is not None:
        cov_override = np.asarray(cov_override, dtype=np.float64)
        if cov_override.shape != C_full.shape:
            raise ValueError(
                f"cov_override shape {cov_override.shape} != observable "
                f"covariance shape {C_full.shape}"
            )
        cov_components["C_analytic"] = np.array(C_full, copy=True)
        C_full = cov_override.copy()

    if not np.all(np.isfinite(C_full)):
        raise ValueError("Non-finite entries in augmented covariance")

    # Template fiducials — the theory ran above, so the template is initialized.
    f_sigmar_fid = float(template.f_sigmar_fid)
    m_fid = float(template.m_fid)

    # Plain ndarray covariance (lsstypes-migration lesson: the array branch of
    # ObservablesGaussianLikelihood is version-stable; the wrapper round-trip
    # is the identity here and routes into upstream debug branches).
    likelihood = ObservablesGaussianLikelihood(
        observables=observable,
        covariance=C_full,
    )

    # Float the Gaussian damping scales with priors centered on the
    # analytically-computed values (analog of the BAO float_sigma_bao;
    # width 2.0 Mpc/h, the DESI Adame+24 Sec 4.2.1 convention). sn0 keeps
    # its desilike yaml prior (norm, scale 1000) — the only stochastic term.
    # Only sigmapar floats. The FoG scale is genuinely uncertain, so it is
    # marginalized with a prior centered on the HOD-derived value. sigmaper
    # stays FIXED at 0: it is not an uncertain quantity but an absent one
    # (FoG is line-of-sight only), and floating a physically-zero parameter
    # would open a marginalization direction that removes real information.
    if float_sigma_damp and "sigmapar" in params:
        likelihood.all_params["sigmapar"].update(
            fixed=False,
            prior={"dist": "norm", "loc": float(params["sigmapar"]), "scale": 2.0},
        )

    cov_components["C_total"] = np.array(C_full, copy=True)
    to_mean = mean_convention(theta_cosmo, cosmo, tracer_bin, z, center=coords_q)
    return {
        "likelihood": likelihood,
        "template": template,
        "params": params,
        "observable": observable,
        "z_eff": float(z),
        "f_sigmar_fid": f_sigmar_fid,
        "m_fid": m_fid,
        "coords": coords,
        # The q's the Fisher is centred on in fiducial coordinates (None in
        # theta's, where they are 1).
        "coords_q": coords_q,
        "to_mean": to_mean,
        # The f_sigmar sigma(f_sigmar) is an error on: the mean labels' value at
        # theta. Fractional errors divide by this, not by f_sigmar_fid.
        "f_sigmar_ref": float(to_mean["f_sigmar"]),
        "shapefit_kp": _SHAPEFIT_KP,
        "shapefit_a": _SHAPEFIT_A,
        "cov_components": cov_components,
        # Survey-geometry diagnostics. n_eff is the FKP V_eff-matched effective
        # density that sets the shot-noise level of the covariance; DESI ships
        # the measured equivalent as num_shotnoise/norm in its full-shape
        # bundles, so exposing it makes that comparison a one-liner
        # (compare_to_desi.py). None when the n(z) slices are unavailable and
        # the plain V_shell density is used instead.
        "n_eff": (None if nbar_3d_eff is None else float(nbar_3d_eff)),
        "nbar_comoving": float(nbar_comoving),
        "V_survey": v_survey,
        # (k, (P0 - P0_tree) / P0_tree) of the covariance's theory on the fit
        # bins up to the kernel grid's kmax; None off the windowed REPT path.
        "loop_over_tree": loop_over_tree,
        # True where no halo mass cut on the grid reaches the sample's density,
        # so b1 is that of the grid's lower edge (`bao_core.mass_cut_at_floor`).
        "mass_cut_at_floor": bao_core.mass_cut_at_floor(log_M_cut),
    }
