import os

# Set display/backend env vars before any library imports can trigger X11 or GPU probes.
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import sys
import warnings
from typing import Dict, List, Optional, Tuple
from scipy.optimize import brentq
from scipy.special import erf
from pathlib import Path
import pandas as pd

# In spawned worker processes, additionally suppress all C-level stderr.
if os.environ.get("_PREP_COVAR_WORKER") == "1":
    os.environ.pop("DISPLAY", None)
    warnings.filterwarnings("ignore")
    _devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(_devnull_fd, 2)
    os.close(_devnull_fd)


import numpy as np
from functools import lru_cache as _lru_cache

# velocileptors uses np.trapezoid (numpy >= 2.0); shim for numpy 1.x.
if not hasattr(np, "trapezoid"):
    np.trapezoid = np.trapz

# Suppress desilike import-time warnings (e.g. missing interpax/jax) before importing
warnings.filterwarnings("ignore")

from desilike.likelihoods.galaxy_clustering import ObservablesGaussianLikelihood
from desilike.observables.galaxy_clustering import (
    ObservablesCovarianceMatrix,
    TracerPowerSpectrumMultipolesObservable,
)
from desilike.observables.galaxy_clustering.covariance import BaseFootprint
from desilike.theories.galaxy_clustering import (
    BAOPowerSpectrumTemplate,
    DampedBAOWigglesTracerPowerSpectrumMultipoles,
)
from desilike.theories.galaxy_clustering.bao import (
    DampedBAOWigglesPowerSpectrumMultipoles,
)
from desilike.theories.primordial_cosmology import get_cosmo

from tracer_forecast_emulator.util import (
    HOD_CONFIGS,
    TRACER_CONFIGS,
    get_tracer_config,
    latin_hypercube_samples,
    ntracers,
    nz_slices_path,
    effective_redshift,
)

warnings.filterwarnings("default")
warnings.filterwarnings("ignore", message=".*EisensteinHu.*")

# Priors matching experiments/num_tracers/prior_args.yaml, plus N_tracers.
DEFAULT_PRIORS = {
    "N_tracers": {"dist": "uniform", "low": 1e5, "high": 1e7},
    "Om": {"dist": "uniform", "low": 0.01, "high": 0.99},
    "Ok": {"dist": "uniform", "low": -0.3, "high": 0.3},
    "w0": {"dist": "uniform", "low": -3.0, "high": 1.0},
    "wa": {"dist": "uniform", "low": -3.0, "high": 2.0},
    "hrdrag": {"dist": "uniform", "low": 10.0, "high": 1000.0},
}

# Constraints from prior_args.yaml.
CONSTRAINTS = {
    "valid_densities": {"params": ["Om", "Ok"], "lower": 0.0, "upper": 1.0},
    "high_z_matter_dom": {"params": ["w0", "wa"], "upper": 0.0},
}

COSMO_MODELS = {
    "base":              ["Om", "hrdrag"],
    "base_w":            ["Om", "w0", "hrdrag"],
    "base_w_wa":         ["Om", "w0", "wa", "hrdrag"],
    "base_omegak":       ["Om", "Ok", "hrdrag"],
    "base_omegak_w_wa":  ["Om", "Ok", "w0", "wa", "hrdrag"],
}

# Fiducial values for fixed parameters
PARAM_DEFAULTS = {"Ok": 0.0, "w0": -1.0, "wa": 0.0}

# Sparse tracers analysed with an isotropic BAO fit (single qiso dilation,
# monopole-only) — matches DESI Adame+24 and the config-space bundle data vectors
# (obs_ells=[0] for these). All other tracers use the anisotropic qpar/qper fit.
_ISO_TRACERS = ("BGS", "QSO")

# ---------------------------------------------------------------------------
# THE fiducial, and the guard that keeps it DESI's
# ---------------------------------------------------------------------------
# One definition, imported by `config_space`, `desi_reference` and `mcmc`.
# Separate copies of a constant drift apart silently, and here it is
# load-bearing in a way a lookup is not.
#
# It has to be DESI's fiducial, not merely a consistent choice of our own.
# DESI's BAO measurement is a set of alphas DEFINED RELATIVE to the frame they
# converted (RA, Dec, z) to comoving coordinates in:
#     alpha_par ~ (D_H/r_d)_true / (D_H/r_d)_fid
# and `desi_reference._triplet_from_recon_cov` converts their sigma_alpha to
# sigma(D/r_d) using OUR fiducial distances. Our q's and their alphas are the
# same quantity ONLY while the two fiducials agree. Drift here does not raise,
# it silently makes every comparison against the bao-recon files compare two
# different things.
FID_COSMOLOGY = {"Om": 0.3152, "hrdrag": 99.08}


def assert_desi_fiducial(fid=None, rtol=1e-3):
    """Check `fid` against cosmoprimo's DESI() fiducial. Raises, not warns.

    Pinned literals checked against the library, rather than read from it: a
    cosmoprimo upgrade that moved DESI() would otherwise change our fiducial
    silently, and this environment HAS been upgraded in place. Failing loudly
    is the point -- it means the library and the pinned value have diverged and
    someone has to decide which is right.

    `hrdrag` is r_drag in Mpc/h (== h * r_drag in Mpc); cosmoprimo returns
    `rs_drag` in Mpc/h for the DESI fiducial, so they compare directly.

    The pinned ln10A_s is checked too: it defines the sigma8 every sampled
    cosmology is given (`_sigma8_fid`).
    """
    from cosmoprimo.fiducial import DESI
    fid = FID_COSMOLOGY if fid is None else fid
    c = DESI()
    for key, ours, theirs in (("Om", fid["Om"], float(c.Omega0_m)),
                              ("hrdrag", fid["hrdrag"], float(c.rs_drag)),
                              ("ln10A_s", _LN10A_S_FID,
                               float(np.log(1e10 * c["A_s"])))):
        if abs(ours - theirs) > rtol * abs(theirs):
            raise ValueError(
                f"fiducial drift: {key} = {ours!r} but cosmoprimo's DESI() "
                f"gives {theirs!r} (rtol {rtol}). DESI's BAO alphas are defined "
                f"relative to THEIR fiducial, so every comparison against the "
                f"bao-recon files silently stops being like-for-like when these "
                f"disagree. Fix the constant or pin the cosmoprimo version -- "
                f"do not widen the tolerance.")
    return True


# ---------------------------------------------------------------------------
# DESI DR1's OWN best-fit cosmology for BAO ALONE -- the published MAP, not a
# summary we assembled.
#
# Source: DESI DR1 BAO cosmology VAC v1.0, iminuit (posterior maximization),
# model `base`, data_release `desi-bao-all`, file `bestfit.minimum.txt`,
# mirrored at
#   ~/data/desi/dr1_fs_cosmo/bao_all.bestfit.minimum.txt
#   https://data.desi.lbl.gov/public/dr1/vac/dr1/bao-cosmo-params/v1.0/
#     iminuit/base/desi-bao-all/bestfit.minimum.txt
#
# `desi-bao-all` is BAO ALONE -- no CMB, no SN, no BBN. That is the right
# variant here: this pipeline forecasts BAO distances and nothing else, so a
# combined-probe MAP would import constraining power the forecast does not have.
#
# It is 2-PARAMETER by construction, and that is physics, not truncation. BAO
# alone constrains the COMBINATION h*r_drag, not h and r_drag separately, so
# the sampled basis is literally (omm, hrdrag) -- exactly the basis this
# pipeline already uses. Nothing is inverted or reassembled. Note rdrag =
# 151.35 against the fiducial's 147.09: with no BBN prior the sound horizon is
# not independently pinned, which is why omega_b / n_s / ln10A_s are ABSENT
# here where shapefit's DR1_BESTFIT carries them.
#
# CAVEAT, the same one shapefit records: this is CLOSURE, not validation. The
# MAP was fitted to the same DR1 BAO measurements we score against, so a
# forecast evaluated here is being compared to the data that placed it.
#
# NOT ADOPTED as the evaluation point; `_FID` stays DESI's fiducial. Two
# reasons survive measurement:
#   - BAO's alphas are ratios TO the fiducial, so the measurement frame IS the
#     fiducial. The bao-recon files carry a 2x2 alpha covariance with no model
#     attached, and `_triplet_from_recon_cov` converts it with our own fiducial
#     distances on both sides -- the comparison works because our fiducial is
#     theirs (`core.assert_desi_fiducial` now enforces that).
#   - closure: the MAP was fitted to the same measurements we score against.
#
# A FRAME argument was also offered and does NOT survive: that residual is
# +0.4% (config) and -0.6% (fourier), opposite in sign.
#
# The fid->MAP shift in sigma is -16.6%. Only -4.1% is the derivative/template
# effect; -13.0% is our own HOD and damping prescriptions being RE-DERIVED at
# the new cosmology, since `build_bao_likelihood` computes b1, Sigma_par/perp
# and sigma_s from it. That is a modelling choice, not BAO signal-to-noise.
# Matched against shapefit (whose
# --fisher-cosmo moves only the evaluation point) the numbers are -4.1% vs
# 0.1%, not a disagreement about physics.
#
# `hrdrag` moves sigma by exactly 0.00%, cancelling in sigma_q and again in the
# ratio to DESI; the fiducial distances move 0.3%.
#
# NB `--cosmology dr1_map` still moves the derived nuisances, because that is
# what build_bao_likelihood does. The derivative effect ALONE needs them pinned.
#
# So a D@MAP + C@fiducial validation is well defined and needs no new plumbing:
# pass a cosmology to the theory, leave `_FID`, the kernels and the window
# alone. What must NOT happen is a wholesale `_FID` move, which is why the
# guard exists.
DR1_BESTFIT = {
    "Om": 0.29352889,        # `omm`, the sampled parameter
    "hrdrag": 101.94944,     # `hrdrag` [Mpc], i.e. h * r_drag
}

# Derived quantities printed in the same file, for cross-checks.
DR1_BESTFIT_DERIVED = {"Omega_m": 0.29353038, "rdrag": 151.35012,
                       "H0rdrag": 10194.944, "omegamh2": 0.13318558,
                       "omch2": 0.11017071, "As": 2.0821789e-09}

# DESI's OWN chi2 at that MAP against the same BAO measurements -- the FLOOR of
# the closure test, as shapefit's DR1_BESTFIT_CHI2_TOTAL is for full shape.
DR1_BESTFIT_CHI2 = 12.660951


def dr1_bestfit_cosmology() -> Dict[str, float]:
    """DR1's BAO-alone best-fit as an (Om, hrdrag) sample.

    Transcribed from the published MAP; see the provenance and the closure
    caveat above. Nothing is solved or assembled -- both entries are columns of
    `bestfit.minimum.txt`.

    NB this is the JOINT MAP. It is not the posterior mean (0.29502) nor the
    marginal mode (0.29067) of the DR1 BAO chain; those differ by up to 1.5%,
    which at BAO's ~2x lever arm is ~3% on sigma.
    """
    return dict(DR1_BESTFIT)


COSMOLOGIES = {"fiducial": lambda: dict(FID_COSMOLOGY),
               "dr1_map": lambda: dict(DR1_BESTFIT)}


def resolve_cosmology(spec):
    """'fiducial' | 'dr1_map' | a dict -> {'Om': ..., 'hrdrag': ...}.

    One resolver so the Fisher, the MCMC and the SYNTHETIC DATA VECTOR cannot
    end up at different points. That is not hypothetical: desilike builds the
    Fourier data vector BY EVALUATING THE THEORY (`data=params`, a dict), so a
    cosmology passed to the derivatives but not to it leaves the residual
    non-zero and fits a deliberately mismatched dataset.

    NB desilike calls that a "mock measurement". It is NOT a mock in the usual
    sense -- no N-body, no EZmock, no noise realisation. It is the model's own
    prediction used as the data, so chi2 is identically 0 at the input
    parameters (verified) and the posterior width comes entirely from the
    covariance and the derivatives. That is what makes the fourier path a
    FORECAST and the config path (which fits DESI's real xi) a FIT.
    """
    if spec is None:
        return dict(FID_COSMOLOGY)
    if isinstance(spec, dict):
        return dict(spec)
    try:
        return COSMOLOGIES[spec]()
    except KeyError:
        raise SystemExit(f"unknown cosmology {spec!r}; "
                         f"choose from {sorted(COSMOLOGIES)} or pass a dict")


# DESI fiducial values for parameters that set the power spectrum's shape and
# amplitude but are not varied in the BAO prior. A sampled cosmology keeps the
# fiducial sigma8 (`_sigma8_fid`), not this ln10A_s, which only defines it.
_OMEGA_B_FID = 0.02237
_MNU_FID = 0.06  # sum of neutrino masses in eV (1 massive neutrino)
_OMEGA_NU_FID = _MNU_FID / 93.14  # neutrino density parameter
_N_S_FID = 0.9649
_LN10A_S_FID = 3.036394  # A_s = 2.083e-9 (AbacusSummit c000)
_H_FID = 0.6736

# Legacy σ-triplet target (superseded by per-tracer emulator_target_names).
SIGMA_TARGET_NAMES = ["sigma_DH_over_rd", "sigma_DM_over_rd", "sigma_DV_over_rd"]

# Per-tracer emulator outputs: isotropic → σ(DV/rd) only; anisotropic → 2×2 via
# (σ_DH/rd, σ_DM/rd, ρ) — PSD by construction, no σ_DV inversion at inference.
ISO_TRACER_BINS_BY_DATASET = {
    "dr1": ("BGS", "QSO"),
    "dr2": ("BGS",),
}
ISO_EMULATOR_TARGET_NAMES = ["sigma_DV_over_rd"]
ANISO_EMULATOR_TARGET_NAMES = [
    "sigma_DH_over_rd",
    "sigma_DM_over_rd",
    "rho_DH_DM",
]
_RHO_CLIP = 1.0 - 1e-6


def is_iso_tracer_bin(tracer_bin: str, data_release: str = "dr1") -> bool:
    """True if the tracer uses a single isotropic σ(DV/rd) emulator output."""
    iso = ISO_TRACER_BINS_BY_DATASET.get(data_release, ISO_TRACER_BINS_BY_DATASET["dr1"])
    return tracer_bin in iso


def emulator_target_names(tracer_bin: str, data_release: str = "dr1") -> List[str]:
    """Emulator output names for a tracer bin and DESI release."""
    if is_iso_tracer_bin(tracer_bin, data_release):
        return list(ISO_EMULATOR_TARGET_NAMES)
    return list(ANISO_EMULATOR_TARGET_NAMES)


def fisher_sigmas_to_emulator_targets(
    sigmas: Dict[str, float],
    tracer_bin: str,
    data_release: str = "dr1",
) -> List[float]:
    """Map a Fisher σ dict to the per-tracer emulator training/inference vector."""
    if is_iso_tracer_bin(tracer_bin, data_release):
        return [float(sigmas["DV_over_rs"])]

    sig_dh = float(sigmas["DH_over_rs"])
    sig_dm = float(sigmas["DM_over_rs"])
    if "rho_DH_DM" in sigmas:
        rho = float(sigmas["rho_DH_DM"])
    else:
        cov_q = sigmas.get("cov_q")
        if cov_q is not None and sigmas.get("apmode") == "qparqper":
            sig_qpar = float(np.sqrt(max(cov_q[0, 0], 0.0)))
            sig_qper = float(np.sqrt(max(cov_q[1, 1], 0.0)))
            denom = max(sig_qpar * sig_qper, 1e-30)
            rho = float(cov_q[0, 1] / denom)
        else:
            c_hm = float(sigmas.get("cov_DH_DM", 0.0))
            denom = max(sig_dh * sig_dm, 1e-30)
            rho = c_hm / denom
    rho = float(np.clip(rho, -_RHO_CLIP, _RHO_CLIP))
    return [sig_dh, sig_dm, rho]

# Integration settings for displacement / reconstruction model
_K_DISP_MIN = 1.0e-4
_K_DISP_MAX = 10.0
_NK_DISP = 512
_NMU_DISP = 64

# Random-to-data catalog ratio assumed in post-reconstruction shot-noise floor.
# Enters the covariance as (1 + 1/alpha) / nbar instead of 1/nbar. A convention,
# not a fit: DESI pipelines use alpha in [20, 50]; 50 is conservative.
_N_RAND_OVER_N_DATA = 50.0

# n(z) slice tables live in the REPO (data/{data_release}/nz_slices), resolved by
# util.nz_slices_path. There is no machine-local copy: a second copy is how a
# machine silently disagrees with what is version-controlled.


def _load_nz_slice_fractions(tracer_bin: str, *, data_release: str
                             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the cosmology-independent n(z) shape for a tracer.

    Returns (z_centers, z_edges, slice_fraction, nbar_file) where:
      - slice_fraction sums to ~1 across the bin
      - nbar_file is `Nbin_file / Vol_bin_file` from the slices table: a VOLUME
        AVERAGE of the tracer over the nominal footprint, NOT the local density.

    THAT DISTINCTION IS THE POINT. `nbar_file` divides the count by the
    geometric shell volume at `file_area_deg2`, so wherever fibre-assignment
    completeness is patchy it sits BELOW the local density DESI's own weights
    are built from. Measured as `nbar_file / NX`:

        BGS 0.987   LRG1 0.990   LRG2 0.990   LRG3 0.981   QSO 0.990
        ELG2 0.825      <- lowest fibre priority, patchiest completeness

    Because of that spread the covariance uses `NX` = n(z)<C_assign> instead
    (worth -8 to -12% on ELG2's sigma). z_eff and the
    config-space driver are on the randoms too. So `nbar_file` reaches NO production quantity: it survives as
    the fallback for a bin with no NX table (LRG3_ELG1) and inside the retained
    non-default "fisher_veff" z_eff convention.

    NB ELG2's 0.825 in this column is NOT a corrupted table. It is this
    definition behaving as designed, in a column no production quantity reads.

    Use `cov_nbar_per_slice` for any density that feeds a result.

    `data_release` is keyword-only and REQUIRED: every caller already threads
    a release for `ntracers`/`tracer_area`, so a missing one here is a bug, and
    a TypeError at the call site is the cheap way to find it.
    """
    path = nz_slices_path(f"{tracer_bin}_nz_slices.csv", data_release)
    df = pd.read_csv(path)
    df = df[df["slice_fraction"] > 0.0].reset_index(drop=True)
    z_lo = df["zlow"].to_numpy(dtype=np.float64)
    z_hi = df["zhigh"].to_numpy(dtype=np.float64)
    z_mid = df["zmid"].to_numpy(dtype=np.float64)
    frac = df["slice_fraction"].to_numpy(dtype=np.float64)
    frac = frac / frac.sum()
    # Use nbar_file column if available (published local n̄ from the n(z) file)
    nbar_file = df["nbar_file"].to_numpy(dtype=np.float64) if "nbar_file" in df.columns \
                else np.zeros_like(frac)
    return z_mid, np.column_stack([z_lo, z_hi]), frac, nbar_file


# FKP pivot power P_0 used in the weight w = 1/(1 + n̄ P_0), per tracer BIN.
# Measured from the vendored `*_desi_nx.csv` tables via fkp_p0_for; for
# single-parent bins this recovers DESI 2024 II Eq. (8.4) / III Table 2.
# These are DESI's DR1 analysis choices (KP3 / Adame+24), not free parameters:
# the weight definition is part of how the published measurements — and their
# quoted z_eff — are constructed.
#
# Used in exactly ONE place: the z_eff derivation below. The V_eff -> n_eff
# mapping does NOT use this pivot -- it band-averages the FKP weight over the
# BAO kernel with the galaxy power P_g(k) computed from the HOD bias
# (_fkp_band_weight_sq), so nothing about the forecast's effective density
# depends on P_0.
# Which z_eff definition the pipeline reports. See _compute_z_eff_from_nz.
#   "desi_eq21"   DESI 2024 III Eq. (2.1): weight (n̄ w_FKP)^2 V   (default)
#   "desi_fkp"    linear FKP weight, n̄ V w_FKP        (not DESI's power)
#   "fisher_veff" FKP squared but with the z-DEPENDENT P_g(k,z)
Z_EFF_CONVENTION = "desi_eq21"


def _fkp_p0_for_tracer(tracer_bin: str, data_release: str = "dr1") -> float:
    """FKP pivot P0 for a tracer BIN, measured from `*_desi_nx.csv`.

    Per BIN, not per tracer_type: DESI 2024 III Table 2 gives LRG1 and LRG2
    8.9e3 but LRG3 8.4e3, so a type-keyed lookup cannot represent them. For
    single-parent bins the measured values recover DESI 2024 II Eq. (8.4);
    the combined LRG3_ELG1 bin is measured rather than transcribed.
    """
    # Delegates to fkp_analytic_cov.fkp_p0_for so there is ONE definition of
    # this lookup, and it raises on a missing pivot: a warning would be
    # swallowed by config_space's filterwarnings("ignore"), and a fallback to
    # LRG's pivot would go unnoticed. Safe import: fkp_analytic_cov is numpy-only and never imports
    # core, so there is no cycle.
    from tracer_forecast_emulator.bao.fkp_analytic_cov import fkp_p0_for
    return fkp_p0_for(tracer_bin, data_release=data_release)


def _nz_scale_factor(tracer_bin: str, n_tracers, data_release: str = "dr1") -> float:
    """alpha = N_tracers / N_dataset, the uniform rescaling of n(z).

    The n(z) slice files record the DESI sample at its own size, so forecasting
    a different N means the density everywhere scales by this factor. Uniform
    scaling holds the SHAPE of n(z) fixed; realistically deeper observation
    also shifts the shape (more high-z objects), so this is the conservative
    model. Returns 1.0 when n_tracers is None, which restores the old
    file-density behaviour exactly.
    """
    if n_tracers is None:
        return 1.0
    ref = float(ntracers(tracer_bin, data_release))
    if not np.isfinite(ref) or ref <= 0.0:
        return 1.0
    return float(n_tracers) / ref


_DESI_NX_CACHE: Dict[str, Optional[Tuple[np.ndarray, np.ndarray]]] = {}


def _desi_nz_geometry(tracer_bin: str, nbar_file, *, data_release: str):
    """(nx, S1) for a tracer's slices, from DESI's own random catalogues.

    `{tracer}_desi_nx.csv` is built from the v1.5 randoms and aggregated onto
    this tracer's slice edges:

      nbar_desi_nx  weighted mean of the `NX` column = n(z) <C_assign>(n_tile)
                    (2411.12020 Eq. 8.3), the density DESI's own `WEIGHT_FKP`
                    is built from. A DENSITY: scales with N_tracers.
      S1_weight     sum of the `WEIGHT` column (completeness x z-failure x
                    imaging systematics, Eqs. 8.1-8.2). Mask, tiling and
                    per-region normalization -- survey GEOMETRY, fixed in N.

    Both are randoms-derived: selection function, not clustering.

    Returns `(nbar_file, None)` with a warning when no table exists, so callers
    fall back to the density form. LRG3_ELG1 (the BAO combined bin) has none --
    it needs the LRG+ELG_LOPnotqso catalogue, which was never extracted.
    """
    # Cache key carries the release: keyed on tracer alone, a DR2 run
    # after a DR1 run in the same process would have been served DR1 rows.
    cache_key = (str(data_release), tracer_bin)
    if cache_key not in _DESI_NX_CACHE:
        try:
            path = nz_slices_path(f"{tracer_bin}_desi_nx.csv", data_release)
        except FileNotFoundError:
            path = None
        entry = None
        if path is not None:
            df = pd.read_csv(path)
            nx = df["nbar_desi_nx"].to_numpy(dtype=np.float64)
            s1 = df["S1_weight"].to_numpy(dtype=np.float64)
            # p0_eff: DESI's OWN FKP pivot, back-solved per object from
            # their WEIGHT_FKP and averaged per slice. Absent in older tables,
            # in which case callers fall back to the scalar tracers.yaml pivot.
            # CALIBRATED per-slice pivot: the one that reproduces DESI's own
            # slice-mean FKP weight when combined with this file's <NX>.
            #
            #     p0 = (1/<w_fkp> - 1) / <NX>
            #
            # NOT the `p0_eff` column, which back-solves per object and then
            # averages. That is wrong for MIXED samples: <NX> is
            # WEIGHT*WEIGHT_FKP-weighted while a per-object <P0>
            # is WEIGHT-weighted, and in a mixed bin NX and P0 are correlated
            # within the slice, so 1/(1+<NX><P0>) != <1/(1+NX P0)>. It cost
            # LRG3_ELG1 -2.370% where this form gives -0.077%.
            #
            # For single-tracer bins the two agree exactly (ratio 1.000), since
            # w_fkp is then a deterministic function of NX.
            ntot = (df["nbar_total"].to_numpy(dtype=np.float64)
                    if "nbar_total" in df.columns else None)
            p0e = None
            if "w_fkp_mean" in df.columns:
                wfm = df["w_fkp_mean"].to_numpy(dtype=np.float64)
                if np.all(np.isfinite(wfm)) and np.all(wfm > 0) and np.all(wfm < 1):
                    p0e = (1.0 / wfm - 1.0) / nx
            ok = (nx.size == len(nbar_file) and np.all(np.isfinite(nx))
                  and np.all(nx > 0) and np.all(np.isfinite(s1))
                  and np.all(s1 > 0))
            if ok and p0e is not None:
                ok = np.all(np.isfinite(p0e)) and np.all(p0e > 0)
                if not ok:
                    warnings.warn(f"{path.name}: non-positive p0_eff; ignoring it")
                    p0e, ok = None, True
            if ok:
                entry = (nx, s1, p0e, ntot)
            else:
                # stderr, not warnings.warn: this module calls
                # filterwarnings("ignore") at import (l.32), so a warning here
                # is swallowed by its OWN module.
                print(f"WARNING {path.name}: {nx.size} rows vs "
                      f"{len(nbar_file)} slices, or non-positive values; "
                      "falling back to nbar_file.", file=sys.stderr, flush=True)
        _DESI_NX_CACHE[cache_key] = entry
    entry = _DESI_NX_CACHE[cache_key]
    if entry is None:
        print(f"WARNING no DESI n(z) geometry table for {tracer_bin!r}; z_eff "
              "falls back to `nbar_file`, which runs 1.19-2.37x high and "
              "degrades agreement with DESI's published z_eff.",
              file=sys.stderr, flush=True)
        return np.asarray(nbar_file, dtype=np.float64), None, None, None
    return entry


def _fid_volume_ratio(tracer_bin: str, cosmo, data_release: str):
    """V_fid / V(cosmo) per slice -- 1.0 when `cosmo` is None.

    DESI's `NX` is a COMOVING density measured in their fiducial frame, so it
    carries that frame's volume: NX = N_gal / V_fid. Forecasting at another
    cosmology the same galaxies fill a different comoving volume, so

        nbar(X) = NX * alpha(N) * V_fid / V(X).

    Dropping the ratio freezes n-bar in the fiducial frame. That is invisible
    at the fiducial and grows to tens of percent at the prior edges, with the
    SIGN FLIPPING between low and high Om (QSO sigma +63% at high Om).
    `N*frac/V` has this scaling right and its normalisation wrong; this keeps
    DESI's normalisation AND the scaling.

    `cosmo=None` means "already in the fiducial frame, do not rescale" -- the
    config path evaluates its geometry at _FID by design, so it passes None and
    is unaffected.
    """
    if cosmo is None:
        return 1.0
    _, z_edges, _, _ = _load_nz_slice_fractions(tracer_bin, data_release=data_release)
    chi3 = (comoving_volume_chi3(cosmo, z_edges[:, 1])
            - comoving_volume_chi3(cosmo, z_edges[:, 0]))
    return _fid_shell_chi3(tracer_bin, data_release) / np.maximum(chi3, 1e-30)


def comoving_volume_chi3(cosmo, z) -> np.ndarray:
    """3x the comoving volume per steradian out to `z`, in (Mpc/h)^3.

    Use it wherever `comoving_radial_distance(z)**3` stands in for a volume. A
    shell of solid angle Omega holds `Omega / 3 * (chi3(z2) - chi3(z1))`.

    chi^3 is only the right expression when space is flat. In general the
    volume element is D_M^2 dchi, not chi^2 dchi, and Omega_k is sampled. Over
    DESI's redshifts chi^3 is wrong by about +-3% (LRG2) to +-10% (QSO) at
    Omega_k = -+0.3. The curved branch is the closed form, Hogg (1999)
    eq. 29, with D_M taken from the engine.

    FLAT IS BIT-IDENTICAL. The branch tests the INPUT Omega_k, and the flat
    branch is the exact expression desilike's `CutskyFootprint.volume` and the
    old call sites evaluated. The engine's D_M is not bit-equal to chi when
    flat (~1e-14), so going through it would move every base label in the
    regression harness's exact compare.
    """
    z = np.asarray(z, dtype=np.float64)
    Ok = float(cosmo["Omega_k"])
    if Ok == 0.0:
        return np.asarray(cosmo.comoving_radial_distance(z), dtype=np.float64) ** 3
    DH = 299792.458 / 100.0                      # Hubble distance, Mpc/h
    x = np.asarray(cosmo.comoving_angular_distance(z), dtype=np.float64) / DH
    u = Ok * x * x
    s = np.sqrt(abs(Ok))
    arc = np.arcsinh(s * x) if Ok > 0 else np.arcsin(s * x)
    with np.errstate(invalid="ignore", divide="ignore"):
        closed = 3.0 * (x * np.sqrt(1.0 + u) - arc / s) / (2.0 * Ok)
    # The closed form cancels catastrophically as Omega_k -> 0 (relative error
    # ~eps/|u|); below |u| = 1e-4 the series is exact to ~1e-12 instead.
    series = x ** 3 * (1.0 - 0.3 * u + (9.0 / 56.0) * u * u)
    return DH ** 3 * np.where(np.abs(u) < 1e-4, series, closed)


def comoving_shell_volume(cosmo, zrange, area_deg2) -> float:
    """Comoving volume of a survey shell, in (Mpc/h)^3. Curvature-aware.

    Replaces desilike's `CutskyFootprint(area, zrange, cosmo=...).volume`. The
    arithmetic is desilike's operation for operation, so a flat cosmology gives
    the same float.
    """
    chi3 = comoving_volume_chi3(cosmo, np.asarray(zrange).flatten())
    return float(float(area_deg2) / (180. / np.pi) ** 2 / 3. * np.diff(chi3, axis=-1).sum())



_FID_CHI3_CACHE: Dict[Tuple[str, str], np.ndarray] = {}


def _fid_shell_chi3(tracer_bin: str, data_release: str) -> np.ndarray:
    """(chi_hi^3 - chi_lo^3) per slice at DESI's FIDUCIAL cosmology.

    Area-free on purpose: only the RATIO against the sampled cosmology is ever
    used, and the sky fraction cancels in it, so this never has to know which
    footprint a caller assumed.
    """
    key = (tracer_bin, data_release)
    if key not in _FID_CHI3_CACHE:
        _, z_edges, _, _ = _load_nz_slice_fractions(tracer_bin, data_release=data_release)
        cosmo_fid = get_cosmo(("DESI", dict(PARAM_DEFAULTS)))
        _FID_CHI3_CACHE[key] = (comoving_volume_chi3(cosmo_fid, z_edges[:, 1])
                                - comoving_volume_chi3(cosmo_fid, z_edges[:, 0]))
    return _FID_CHI3_CACHE[key]


def cov_nbar_per_slice(tracer_bin: str, frac, V_bin, n_tracers, *,
                       data_release: str = "dr1", cosmo=None):
    """Per-slice comoving density for the COVARIANCE path.

    Returns (nbar, source) with source in {"NX", "N*frac/V"}.

    `N_tracers * frac / V` is a VOLUME AVERAGE over the nominal footprint,
    while z_eff uses DESI's `NX` = n(z)<C_assign> -- the LOCAL density their
    own weights are built from. The two differ, most where fibre-assignment
    completeness is patchy (ELG2), and one sample must have one density for
    z_eff, shot noise and FKP weighting.

    Prefers NX, scaled to the requested N by the same `_nz_scale_factor` z_eff
    uses, so both halves describe the same sample. Exactly linear in
    N_tracers, which `config_space` relies on when it caches `nbar_per_N`.

    Falls back to `N*frac/V` when a tracer has no NX table, so a partial
    data_release degrades to the volume average rather than raising -- and says
    so, because a silent fallback here changes sigma without any visible sign.
    """
    frac = np.asarray(frac, dtype=np.float64)
    V_bin = np.asarray(V_bin, dtype=np.float64)
    fallback = (float(n_tracers) * frac) / np.maximum(V_bin, 1.0)

    _, _, _frac_unused, nbar_file = _load_nz_slice_fractions(
        tracer_bin, data_release=data_release)
    nx, s1, p0, ntot = _desi_nz_geometry(tracer_bin, nbar_file, data_release=data_release)
    if s1 is None or np.asarray(nx).shape != frac.shape:
        return fallback, "N*frac/V"

    # `nbar_total` is the TOTAL density -- for a combined bin the SUM over
    # parent populations, identical to <NX> for a single-parent one. That is
    # what the covariance needs: how many objects are there, not the FKP-weighted
    # mean across two samples. With it no mixed-bin special case is needed; the
    # p0_eff MIXED test below is a guard for tables without the column.
    if ntot is not None and np.asarray(ntot).shape == frac.shape:
        return (np.asarray(ntot, dtype=np.float64)
                * _nz_scale_factor(tracer_bin, n_tracers, data_release)
                * _fid_volume_ratio(tracer_bin, cosmo, data_release)), "NX total"

    # MIXED bins must NOT use NX here. For a combined catalogue DESI's
    # `NX` is each object's PARENT-sample density -- exactly what its own FKP
    # weight needs -- so the slice mean is a weighted average of the parents,
    # not their sum. The covariance needs the TOTAL density of the sample.
    #
    # Measured on LRG3_ELG1: <NX> 2.39e-4 against 4.28e-4 from N*frac/V, and
    # the latter is right because 4.28e-4 ~ 1.99e-4 (LRG3 alone) + 2.3e-4
    # (ELG1) -- a sum. Using NX there would inflate 1/n by 1.79x.
    #
    # Detected by the p0_eff signature: a bin whose back-solved
    # pivot is not constant is a mixed sample. Self-describing, so a future
    # combined bin is handled without anyone remembering to special-case it.
    if p0 is not None and float(np.max(p0)) / float(np.min(p0)) > 1.01:
        return fallback, "N*frac/V (mixed bin)"

    return np.asarray(nx, dtype=np.float64) * _nz_scale_factor(
        tracer_bin, n_tracers, data_release), "NX"


def _compute_z_eff_from_nz(
    tracer_bin: str,
    cosmo,
    fo,
    area_deg2: float,
    b1: float,
    k_pivot: float = 0.14,
    n_tracers=None,
    data_release: str = "dr1",
) -> float:
    """Effective redshift from the n(z) slices.

    Dispatches on `Z_EFF_CONVENTION`. The default is DESI's FKP-weighted
    definition (`util.effective_redshift`), which ignores `cosmo`, `fo`, `area_deg2`, `b1` and
    `k_pivot` -- they are kept in the signature because the V_eff convention
    below still needs them and the call sites are shared.

    `n_tracers` rescales n(z) (see `_nz_scale_factor`); None evaluates at the
    data_release's own density. BOTH conventions carry the dependence -- the V_eff
    weight is the same FKP factor squared, so it has the same two
    alpha-independent limits and the same sliding in between.

    The V_eff convention, retained for regression comparison:

    z_eff = Σᵢ zᵢ Vᵢ_eff / Σᵢ Vᵢ_eff,    Vᵢ_eff = Vᵢ × (nᵢ Pᵢ / (1 + nᵢ Pᵢ))²

    with V_i = comoving shell volume of slice i, n_i = nbar_file at slice i,
    P_i = b1² P_lin(k_p, z_i). The (nP/(1+nP))² factor is the FKP weight squared
    that defines V_eff_i (the BAO-mode constraining volume contributed by the
    slice). z_eff is then the V_eff-weighted mean of slice midpoints.

    In the dense-tracer limit (nP ≫ 1), this collapses to V-weighting →
    matches the volume-weighted slice mean. In the sparse-tracer limit
    (nP ≪ 1) it becomes V × n² P²-weighting → up-weights the slices where
    the tracer is densest. Matches DESI Adame+24 Sec 2.5 convention up to
    a slowly-varying overall prefactor that does not change the weighted mean.

    k_pivot ≈ √2/Σ_silk ≈ 0.14 h/Mpc is the BAO Fisher kernel peak.

    That convention answers "where does this bin's constraining power sit",
    which is the right weighting for V_eff itself -- and V_eff still uses it.
    It is the wrong weighting for the redshift a measurement is REPORTED at,
    because DESI's compressed parameters are defined at their z_eff.
    """
    if Z_EFF_CONVENTION in ("desi_eq21", "desi_fkp"):
        return effective_redshift(tracer_bin, n_tracers=n_tracers,
                                  data_release=data_release)
    if Z_EFF_CONVENTION != "fisher_veff":
        raise ValueError(f"Unknown Z_EFF_CONVENTION {Z_EFF_CONVENTION!r}")

    z_mid, z_edges, _frac, nbar_file = _load_nz_slice_fractions(
        tracer_bin, data_release=data_release)
    if z_mid.size == 0:
        raise ValueError(f"No valid n(z) slices for tracer {tracer_bin}")

    z_lo = z_edges[:, 0]
    z_hi = z_edges[:, 1]
    sky_frac = float(area_deg2) / 41252.96
    V_bin = (4.0 / 3.0) * np.pi * (comoving_volume_chi3(cosmo, z_hi)
                                   - comoving_volume_chi3(cosmo, z_lo)) * sky_frac

    P_g = np.empty_like(z_mid, dtype=np.float64)
    for i, z in enumerate(z_mid):
        pk = _linear_pk_1d(fo, z=float(z))
        P_g[i] = float(b1) ** 2 * float(pk(np.array([k_pivot]))[0])

    nP = (np.asarray(nbar_file, dtype=np.float64)
          * _nz_scale_factor(tracer_bin, n_tracers, data_release)) * P_g
    fkp_sq = (nP / (1.0 + nP)) ** 2
    V_eff_per_slice = V_bin * fkp_sq

    if V_eff_per_slice.sum() <= 0.0:
        # Degenerate FKP weights (e.g. nbar_file all zero); fall back to V-weighted mean.
        return float(np.sum(V_bin * z_mid) / np.sum(V_bin))
    return float(np.sum(z_mid * V_eff_per_slice) / np.sum(V_eff_per_slice))


# BAO Fisher information kernel for the V_eff band integral.
#
# Per-tracer V_eff for BAO σ(α) forecasting is the survey volume weighted by
# the band-averaged FKP signal-to-noise:
#
#     V_eff = ∫ d³r [n(r)P(k)/(1+n(r)P(k))]²
#
# where the relevant k-band weight is the BAO Fisher kernel
#
#     dF/dk ∝ k² × |dlnP_wig/dlnα|² × (n̄P/(1+n̄P))²
#           ∝ k² × (k r_d cos(k r_d))² × exp(-k²Σ²) × (n̄P/(1+n̄P))²
#           ≈ k⁴ × exp(-k²Σ²) × (n̄P/(1+n̄P))²
#
# after averaging the rapid BAO oscillation. Σ = Σ_silk_eff ≈ 10 Mpc/h gives
# the right BAO peak location; the exact value matters at the ~few-percent
# level because the weight is broad. Evaluating at a single k_BAO=0.14
# (the previous behavior) ignores the high V_eff at low k where P_lin grows
# — this is why sparse low-bias tracers (ELG2, QSO) were so over-pessimistic.
_BAO_K_GRID = np.geomspace(0.01, 0.5, 200)  # h/Mpc, log-spaced
_BAO_SIGMA_KERNEL = 10.0  # Mpc/h, BAO Fisher info envelope (Silk-damped k r_d²)
_BAO_W_K2 = _BAO_K_GRID ** 4 * np.exp(-(_BAO_K_GRID * _BAO_SIGMA_KERNEL) ** 2)
_BAO_W_K2_NORM = float(np.trapezoid(_BAO_W_K2, _BAO_K_GRID))


def _fkp_band_weight_sq(nbar_3d: float, P_gk: np.ndarray) -> float:
    """BAO-Fisher-weighted ⟨(n̄P(k)/(1+n̄P(k)))²⟩ for one redshift slice.

    P_gk is the galaxy power at k = _BAO_K_GRID. The returned value is in
    [0,1] and is the effective fraction of the shell volume that contributes
    to the BAO-mode covariance at this slice.
    """
    nP = nbar_3d * np.asarray(P_gk, dtype=np.float64)
    fkp_sq = (nP / (1.0 + nP)) ** 2
    return float(np.trapezoid(_BAO_W_K2 * fkp_sq, _BAO_K_GRID) / _BAO_W_K2_NORM)


@_lru_cache(maxsize=None)
def _slice_nx_hist(tracer_bin: str, data_release: str = "dr1"):
    """Per-slice (NX, sum WEIGHT) histograms from `data/{release}/fkp_moments/`.

    Cached: `build_bao_likelihood` runs once per sampled cosmology, and this is
    a fixed property of the randoms.
    """
    from tracer_forecast_emulator.util import reference_table_path
    from pathlib import Path as _P
    d = np.load(_P(reference_table_path(data_release, "desi_data.csv")).parent
                / "fkp_moments" / f"{tracer_bin}_fkp_moments.npz")
    return (np.asarray(d["slice_nx"], dtype=np.float64),
            np.asarray(d["slice_wsum"], dtype=np.float64),
            np.asarray(d["slice_offsets"], dtype=np.int64))


def _fkp_band_weight_sq_randoms(tracer_bin: str, i_slice: int,
                                nbar_3d: float, P_gk, *,
                                data_release: str = "dr1") -> float | None:
    """`_fkp_band_weight_sq` averaged over the slice's REAL density distribution.

    The scalar form evaluates f(<n>) where the integral wants <f(n)> -- the same
    Jensen approximation the config path's randoms-derived FKP moments avoid,
    in the Fourier path's variable. Since f is concave in n over the relevant range, a
    slice mean biases V_eff HIGH and so sigma low, worst where the selection
    function is patchiest (ELG2, lowest fibre priority).

    The histogram supplies the SHAPE only: it is rescaled so its weighted mean is
    exactly the `nbar_3d` the caller already computed, which keeps every existing
    density correction (alpha(N), the fiducial volume ratio, NX vs nbar_file) intact
    and makes this a pure variance restoration. If the distribution is a delta
    function the result is the scalar form EXACTLY, which is the regression test.

    Returns None when the bin has no usable table, so the caller keeps the
    scalar form rather than silently getting a different quantity.
    """
    # No combined-bin gate: the band weight and the I integrals in
    # `fkp_analytic_cov` trust the same bins, so neither can disagree with the
    # other about a combined bin.
    try:
        nx_all, w_all, offs = _slice_nx_hist(tracer_bin, data_release)
    except FileNotFoundError:
        return None
    if i_slice + 1 >= offs.size:
        return None
    lo, hi = int(offs[i_slice]), int(offs[i_slice + 1])
    if hi <= lo:
        return None
    nx, w = nx_all[lo:hi], w_all[lo:hi]
    mean = float(np.sum(w * nx) / np.sum(w))
    if not (mean > 0):
        return None
    n = nx * (float(nbar_3d) / mean)
    nP = n[:, None] * np.asarray(P_gk, dtype=np.float64)[None, :]
    fkp_sq = (nP / (1.0 + nP)) ** 2
    band = np.trapezoid(_BAO_W_K2[None, :] * fkp_sq, _BAO_K_GRID, axis=1) / _BAO_W_K2_NORM
    return float(np.sum(w * band) / np.sum(w))


def _compute_v_eff_fkp(
    cosmo,
    area_deg2: float,
    tracer_bin: str,
    fkp_weight_sq_per_bin: np.ndarray,
    *,
    data_release: str,
) -> Tuple[float, float]:
    """Compute FKP-weighted V_eff at the given cosmology.

    Returns (V_eff, V_shell) in (Mpc/h)^3.

    fkp_weight_sq_per_bin is the band-averaged ⟨(n̄P/(1+n̄P))²⟩ per
    redshift slice, computed by the caller via _fkp_band_weight_sq using
    cosmology-driven P_g(k,z) on the _BAO_K_GRID.
    """
    z_mid, z_edges, frac, _ = _load_nz_slice_fractions(
        tracer_bin, data_release=data_release)
    z_lo = z_edges[:, 0]
    z_hi = z_edges[:, 1]
    sky_frac = float(area_deg2) / 41252.96
    V_bin = (4.0 / 3.0) * np.pi * (comoving_volume_chi3(cosmo, z_hi)
                                   - comoving_volume_chi3(cosmo, z_lo)) * sky_frac
    V_shell = float(V_bin.sum())
    V_eff = float(np.sum(V_bin * np.asarray(fkp_weight_sq_per_bin)))
    return V_eff, V_shell


def _sample_constrained_pair(
    low1: float, high1: float,
    low2: float, high2: float,
    n: int,
    rng: np.random.Generator,
    sum_lower: float | None = None,
    sum_upper: float | None = None,
) -> np.ndarray:
    """Sample n points uniformly from a 2D box with a linear sum constraint."""
    out = np.empty((n, 2), dtype=np.float64)
    filled = 0
    while filled < n:
        batch = rng.uniform(
            [low1, low2], [high1, high2], size=(max(n - filled, 256) * 3, 2)
        )
        valid = np.ones(len(batch), dtype=bool)
        if sum_lower is not None:
            valid &= (batch[:, 0] + batch[:, 1]) > sum_lower
        if sum_upper is not None:
            valid &= (batch[:, 0] + batch[:, 1]) < sum_upper
        good = batch[valid]
        take = min(len(good), n - filled)
        out[filled : filled + take] = good[:take]
        filled += take
    return out


def _prior_bounds(spec, sigma_clip):
    """(low, high) of one prior: its box, or a normal's +-sigma_clip interval."""
    if spec["dist"] == "normal":
        mu, sigma = float(spec["mu"]), float(spec["sigma"])
        return mu - sigma_clip * sigma, mu + sigma_clip * sigma
    return float(spec["low"]), float(spec["high"])


def add_cosmo_samples_args(p) -> None:
    """The generators' --cosmo-samples options (`InputSampler`'s file mode)."""
    p.add_argument(
        "--cosmo-samples", type=str, default=None, metavar="NPZ",
        help="Draw the cosmology parameters from this file of prior samples "
             "(an .npz with `samples` and a JSON `metadata` naming its "
             "`param_names`, e.g. bedcosmo's tempered DR1 prior chains) instead "
             "of the prior box. N_tracers is still a Latin hypercube over its "
             "box. Its path, sha256 and metadata are written to "
             "{name}_meta.json.",
    )
    p.add_argument(
        "--cosmo-uniform-fraction", type=float, default=0.0,
        help="With --cosmo-samples: the fraction of rows drawn uniformly "
             "(over --cosmo-uniform-box) instead, so the prior's tails stay "
             "covered. Recorded per row as `from_cosmo_samples`.",
    )
    p.add_argument(
        "--cosmo-uniform-box", choices=("prior", "samples"), default="prior",
        help="Where the uniform rows are drawn: 'prior' (default), the model's "
             "prior box and constraints -- the support bedcosmo's prior samples "
             "from, so the emulator covers every cosmology it can draw -- or "
             "'samples', the samples' own range (see --cosmo-uniform-quantile).",
    )
    p.add_argument(
        "--cosmo-uniform-quantile", type=float, default=0.0,
        help="With --cosmo-uniform-box samples: the uniform box is the samples' "
             "[q, 1-q] quantile range per parameter (default 0: their full "
             "extent, set by a few extreme chain draws).",
    )


def input_sampler_from_args(args, priors, constraints) -> "InputSampler":
    """The `InputSampler` the --cosmo-samples options and --seed/--sigma-clip name."""
    if not args.cosmo_samples and (args.cosmo_uniform_fraction or args.cosmo_uniform_quantile):
        raise SystemExit("--cosmo-uniform-fraction/--cosmo-uniform-quantile need --cosmo-samples")
    return InputSampler(
        priors, constraints, seed=args.seed, sigma_clip=args.sigma_clip,
        samples_path=args.cosmo_samples, uniform_fraction=args.cosmo_uniform_fraction,
        uniform_box=args.cosmo_uniform_box, box_quantile=args.cosmo_uniform_quantile)


def describe_input_sampler(sampler) -> str | None:
    """One line on where a file-mode sampler's cosmologies come from."""
    if not sampler.from_samples:
        return None
    return (f"Cosmology from samples: {sampler.provenance['path']} "
            f"({sampler.provenance['n_rows']} rows, "
            f"{sampler.uniform_fraction:.0%} uniform over the "
            f"{sampler.provenance['uniform_box']} box "
            f"{sampler.provenance['bounding_box']})")


class InputSampler:
    """The label generator's inputs, drawn one stratified batch at a time.

    Two ways to draw the cosmology:

    * the prior box (default): every prior outside a constraint from one Latin
      hypercube; each constrained pair (`constraints`, e.g. Omega_m + Omega_k)
      uniform over its box, rejecting draws that break the sum.
    * a prior-sample file (`samples_path`): an .npz with `samples` (N, D) and a
      JSON `metadata` whose `param_names` name the D columns, as bedcosmo's
      tempered DR1 prior chains are written (`bedcosmo.num_tracers.prior`). Its
      columns must be exactly the cosmology parameters in `priors`. Rows are
      consumed in a seeded permutation, so no file row is used twice. A fraction
      `uniform_fraction` is instead drawn uniformly, rejecting draws that break
      `constraints`, to keep the prior's tails covered; each row's
      `from_samples` records which it was. `uniform_box` sets where:
      'prior' (default), the `priors` box (a normal prior's is its
      +-sigma_clip interval) -- the support the samples' prior has,
      so an emulator trained on these rows covers every cosmology that prior
      can draw -- or 'samples', the samples' [box_quantile, 1 - box_quantile]
      range per parameter (0 is their full extent, which a long chain sets by a
      few extreme draws).

    N_tracers, and any other prior the cosmology does not cover, comes from a
    Latin hypercube in both. `draw(n)` is one batch whose hypercube has exactly
    n strata, so each batch is stratified on its own; batch k is seeded
    `seed + k`.
    """

    def __init__(self, priors, constraints=None, seed=0, sigma_clip=4.0,
                 samples_path=None, uniform_fraction=0.0, uniform_box="prior",
                 box_quantile=0.0):
        self.priors = dict(priors)
        self.constraints = dict(constraints or {})
        self.seed = int(seed)
        self.sigma_clip = float(sigma_clip)
        self._batch = 0
        self.from_samples = samples_path is not None
        self.provenance = None
        if not self.from_samples:
            if uniform_fraction or box_quantile:
                raise ValueError("uniform_fraction and box_quantile need samples_path")
            return

        import hashlib
        import json as _json
        path = Path(samples_path).expanduser().resolve()
        with np.load(path, allow_pickle=False) as z:
            samples = np.asarray(z["samples"], dtype=np.float64)
            meta = _json.loads(str(z["metadata"]))
        names = list(meta["param_names"])
        cosmo = [p for p in self.priors if p != "N_tracers"]
        if sorted(names) != sorted(cosmo):
            raise ValueError(f"{path} has columns {names}; the model varies {cosmo}")
        if not 0.0 <= uniform_fraction < 1.0:
            raise ValueError(f"uniform_fraction must be in [0, 1), got {uniform_fraction}")
        if uniform_box not in ("prior", "samples"):
            raise ValueError(f"uniform_box must be 'prior' or 'samples', got {uniform_box!r}")
        if not 0.0 <= box_quantile < 0.5:
            raise ValueError(f"box_quantile must be in [0, 0.5), got {box_quantile}")
        if box_quantile and uniform_box != "samples":
            raise ValueError("box_quantile trims the samples' box; it needs uniform_box='samples'")
        self.param_names = names
        self.samples = samples
        self.uniform_fraction = float(uniform_fraction)
        if uniform_box == "prior":
            bounds = [_prior_bounds(self.priors[p], self.sigma_clip) for p in names]
            self.low = np.array([b[0] for b in bounds], dtype=np.float64)
            self.high = np.array([b[1] for b in bounds], dtype=np.float64)
        else:
            self.low = np.quantile(samples, box_quantile, axis=0)
            self.high = np.quantile(samples, 1.0 - box_quantile, axis=0)
        self._rng = np.random.default_rng(self.seed)
        self._order = self._rng.permutation(len(samples))
        self._next = 0
        self.provenance = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "n_rows": len(samples),
            "uniform_fraction": self.uniform_fraction,
            "uniform_box": uniform_box,
            "box_quantile": float(box_quantile),
            "bounding_box": {p: [float(lo), float(hi)]
                             for p, lo, hi in zip(names, self.low, self.high)},
            "seed": self.seed,
            "source_metadata": meta,
        }

    def draw(self, n):
        """One batch of n input rows."""
        seed = self.seed + self._batch
        self._batch += 1
        if not self.from_samples:
            return self._box_rows(n, seed)
        rest = {k: v for k, v in self.priors.items() if k not in self.param_names}
        lhs = (latin_hypercube_samples(rest, n_samples=n, seed=seed,
                                       sigma_clip=self.sigma_clip)
               if rest else [{}] * n)
        return [{**d, **c} for d, c in zip(lhs, self._sample_rows(n))]

    def _box_rows(self, n, seed):
        rng = np.random.default_rng(seed)
        constrained = {p for spec in self.constraints.values() for p in spec["params"]}
        free = {k: v for k, v in self.priors.items() if k not in constrained}
        rows = (latin_hypercube_samples(free, n_samples=n, seed=seed,
                                        sigma_clip=self.sigma_clip)
                if free else [{} for _ in range(n)])
        for spec in self.constraints.values():
            p1, p2 = spec["params"]
            pair = _sample_constrained_pair(
                low1=self.priors[p1]["low"], high1=self.priors[p1]["high"],
                low2=self.priors[p2]["low"], high2=self.priors[p2]["high"],
                n=n, rng=rng, sum_lower=spec.get("lower"), sum_upper=spec.get("upper"))
            for row, (v1, v2) in zip(rows, pair):
                row[p1], row[p2] = float(v1), float(v2)
        return rows

    def _passes(self, row):
        for spec in self.constraints.values():
            s = sum(row[p] for p in spec["params"])
            if spec.get("lower") is not None and not s > spec["lower"]:
                return False
            if spec.get("upper") is not None and not s < spec["upper"]:
                return False
        return True

    def _uniform_row(self):
        while True:
            row = dict(zip(self.param_names,
                           self._rng.uniform(self.low, self.high).tolist()))
            if self._passes(row):
                return row

    def _sample_rows(self, n):
        rows = []
        for _ in range(n):
            if self._rng.random() < self.uniform_fraction:
                row = self._uniform_row()
                row["from_samples"] = 0.0
            else:
                if self._next >= len(self._order):
                    raise RuntimeError(
                        f"all {len(self._order)} cosmology samples used; "
                        "the file is too small for this run")
                row = dict(zip(self.param_names,
                               self.samples[self._order[self._next]].tolist()))
                self._next += 1
                row["from_samples"] = 1.0
            rows.append(row)
        return rows


def _load_nz_slices(nz_slices_path: str | Path) -> pd.DataFrame:
    """Load a `*_nz_slices.csv` table (built by `survey/make_nz_slices.py`)."""
    path = Path(nz_slices_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Could not find n(z) slices file: {path}")

    df = pd.read_csv(path)

    required = {"zmid", "zlow", "zhigh", "slice_fraction"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    df = df.copy()
    df = df[df["slice_fraction"] > 0].reset_index(drop=True)

    frac_sum = float(df["slice_fraction"].sum())
    if not np.isfinite(frac_sum) or frac_sum <= 0:
        raise ValueError(f"Bad slice_fraction sum in {path}: {frac_sum}")

    # Make robust against small CSV/rounding errors.
    df["slice_fraction"] = df["slice_fraction"] / frac_sum

    return df


@_lru_cache(maxsize=1)
def _sigma8_fid() -> float:
    """sigma8 of total matter at z = 0 in DESI's fiducial cosmology, the one
    amplitude every sampled BAO cosmology has. One CLASS run per process."""
    return float(get_cosmo(("DESI", {
        "Omega_m": FID_COSMOLOGY["Om"],
        "Omega_k": PARAM_DEFAULTS["Ok"],
        "w0_fld": PARAM_DEFAULTS["w0"],
        "wa_fld": PARAM_DEFAULTS["wa"],
        "h": _H_FID,
        "omega_b": _OMEGA_B_FID,
        "n_s": _N_S_FID,
        "logA": _LN10A_S_FID,
    })).sigma8_m)


def _to_bao_cosmo_params(sample: Dict[str, float]) -> Tuple[Dict[str, float], float]:
    """
    Convert BAO prior parameters to desilike cosmology parameters.

    Fixes h to the DESI fiducial value, matching the DESI BAO parameterization
    where h is fixed and hrdrag is a free parameter entering through rd = hrdrag / h.

    The amplitude is fixed through sigma8, with A_s derived. BAO does not
    constrain it, but the forecast needs one: the damping and the halo model
    that sets b1 depend on the clustering at the tracer's redshift. A fixed A_s
    would let sigma8 follow the growth of each cosmology. Near w0 + wa = 0 and
    at low Omega_m it collapses, no halo occupation reaches the tracer's
    density, and sigma diverges. Holding sigma8 does not make the linear P(k)
    below Omega_m ~ 0.072 separable into wiggles and a smooth part.
    """
    Om = float(sample["Om"])
    omega_cdm = Om * _H_FID**2 - _OMEGA_NU_FID - _OMEGA_B_FID
    if omega_cdm <= 0:
        raise ValueError(
            f"Om={Om:.4f} too small: omega_cdm={omega_cdm:.4f} < 0 "
            f"(need Om > {(_OMEGA_B_FID + _OMEGA_NU_FID) / _H_FID**2:.4f})"
        )

    theta_cosmo = {
        "Omega_m": Om,
        "Omega_k": float(sample["Ok"]),
        "w0_fld": float(sample["w0"]),
        "wa_fld": float(sample["wa"]),
        "h": _H_FID,
        "omega_b": _OMEGA_B_FID,
        "n_s": _N_S_FID,
        "sigma8": _sigma8_fid(),
    }
    return theta_cosmo, float(sample["hrdrag"])



def fid_over_rd(template, hrdrag):
    """(DH, DM, DV)/r_d at the REQUESTED `hrdrag`, not CLASS's derived r_drag.

    `_to_bao_cosmo_params` fixes h and omega_b, so CLASS derives r_drag from
    Omega_m alone and the SAMPLED `hrdrag` reaches only `info["rd"]`, which
    nothing consumes -- both frames read `template.*_over_rd_fid`. Without this
    rescale the parameter is INERT: sigma and DH_fid are identical for any
    hrdrag, while every training set samples it over 10-1000.

    D_H/r_d = c / (100 E(z) h r_d) = c / (100 E(z) * hrdrag), so the ratio is
    EXACTLY proportional to 1/hrdrag. Rescale by (derived / requested).

    APPLIED AT THE CONSUMER, not by mutating the template: desilike recomputes
    `*_over_rd_fid` from the cosmology whenever the pipeline is evaluated, so an
    override survives construction but is silently wiped by the first call.

    `hrdrag` is a NORMALISATION here, not a physical sound horizon. Moving r_d
    physically would also shift the BAO wiggle in k relative to the survey and
    so change sigma_q, but with h and omega_b fixed no cosmology in this family
    has r_drag = 1000 Mpc/h, so that reading is unavailable over the sampled
    prior. Under the normalisation reading sigma_q is untouched and the labels
    scale as 1/hrdrag exactly -- which makes
    `d log sigma / d log hrdrag == -1` an EXACT test, not a tolerance.
    """
    scale = float(template.cosmo.rs_drag) / float(hrdrag)
    return (float(template.DH_over_rd_fid) * scale,
            float(template.DM_over_rd_fid) * scale,
            float(template.DV_over_rd_fid) * scale)


def _linear_pk_1d(fo, z: float):
    """
    Return a callable P_lin(k, z) in (Mpc/h)^3 for delta_cb.
    """
    pk = fo.pk_interpolator(of="delta_cb").to_1d(z=z)
    return lambda k: np.asarray(pk(k), dtype=np.float64)


def _sigma_v_sq_1loop_rsd(pk_lin_1d) -> Tuple[float, float, float]:
    """
    Return the three 1-loop Lagrangian displacement-variance pieces needed to
    build the full 1-loop BAO damping in redshift space.

    Returns (sv2, sv2_dot, sv2_ddot) where
        sv2       = 0.5 * sigmaloop        (density-density, coeff of 1 in Sigma_par^2)
        sv2_dot   = 0.5 * sigmaloopdot     (density-velocity cross, coeff of 2f)
        sv2_ddot  = 0.5 * sigmaloopddot    (velocity-velocity, coeff of f^2)

    With these, the 1-loop contributions are
        Sigma_perp^2 += sv2
        Sigma_par^2  += sv2 + 2f * sv2_dot + f^2 * sv2_ddot.

    The naive (1+f)^2 boost on the density piece assumes sv2_dot = sv2_ddot = sv2,
    which is only exact at linear order. At 1-loop the velocity divergence P_theta-theta
    picks up stronger mode-coupling corrections than P_delta-delta, so sv2_dot and
    sv2_ddot differ from sv2 (typically sv2_dot ~ 2*sv2, sv2_ddot ~ 3*sv2).
    """
    from velocileptors.LPT.velocity_moments_fftw import VelocityMoments

    k = np.geomspace(1.0e-4, 20.0, 2000)
    pk = np.clip(pk_lin_1d(k), 0.0, None)
    vm = VelocityMoments(k, pk, one_loop=True, shear=False, third_order=False)
    return (
        0.5 * float(vm.sigmaloop),
        0.5 * float(vm.sigmaloopdot),
        0.5 * float(vm.sigmaloopddot),
    )


def _sigma_nl_pre_from_pk(
    pk_lin_1d,
    f: float,
    sv2_1loop: float = 0.0,
    sv2_1loop_dot: float = 0.0,
    sv2_1loop_ddot: float = 0.0,
) -> Tuple[float, float]:
    """
    Compute pre-reconstruction BAO damping scales from the linear + 1-loop displacement
    variance, using the full 1-loop redshift-space decomposition.

    Linear:
        sv2_lin = (1/6 pi^2) int dk P_lin(k)
        Sigma_perp^2_lin = sv2_lin
        Sigma_par^2_lin  = (1+f)^2 sv2_lin     (exact, since sv2_dot = sv2_ddot = sv2 at lin)

    1-loop:
        Sigma_perp^2 += sv2_1loop
        Sigma_par^2  += sv2_1loop + 2f sv2_1loop_dot + f^2 sv2_1loop_ddot
    """
    k = np.geomspace(_K_DISP_MIN, _K_DISP_MAX, _NK_DISP)
    pk = np.clip(pk_lin_1d(k), 0.0, None)
    sv2_lin = float(np.trapz(pk, k) / (6.0 * np.pi**2))
    f = float(f)

    sigma_perp_sq = sv2_lin + float(sv2_1loop)
    sigma_par_sq = (
        (1.0 + f) ** 2 * sv2_lin
        + float(sv2_1loop)
        + 2.0 * f * float(sv2_1loop_dot)
        + f**2 * float(sv2_1loop_ddot)
    )
    sigma_perp_pre = np.sqrt(max(sigma_perp_sq, 0.0))
    sigma_par_pre = np.sqrt(max(sigma_par_sq, 0.0))
    return sigma_perp_pre, sigma_par_pre


def _sigma_nl_post_from_recon(
    pk_lin_1d,
    b1: float,
    f: float,
    nbar_comoving: float,
    smoothing_scale: float,
    sv2_1loop: float = 0.0,
    sv2_1loop_dot: float = 0.0,
    sv2_1loop_ddot: float = 0.0,
    n_iter: int = 1,
) -> Tuple[float, float]:
    """
    Anisotropic post-reconstruction residual BAO damping via 2D (k, mu) integration,
    plus the 1-loop redshift-space displacement variance that survives reconstruction.

    The Wiener filter uses the redshift-space galaxy power spectrum
    P_g(k, mu) = (b1 + f*mu^2)^2 P_lin(k), so reconstruction efficiency
    varies with mu (line-of-sight vs transverse).

    W(k, mu) = P_g(k, mu) / [P_g(k, mu) + 1/nbar]
    T_res(k, mu) = [1 - S(k) W(k, mu)]^n_iter

    The exponent n_iter models *iterative* reconstruction (White 2015,
    Schmittfull+2017). Each iteration of IFT recon re-filters the residual
    field, so after N iterations the residual transfer is approximately
    (1 - SW)^N assuming the Wiener filter is held fixed across iterations.
    DESI BAO uses N=3, which is the default here.

    Linear-theory residual:
        sigma_perp^2 = 1/(2 pi^2) int dk P(k) int_0^1 dmu (1-mu^2)/2 T_res^2
        sigma_par^2  = (1+f)^2 * 1/(2 pi^2) int dk P(k) int_0^1 dmu mu^2 T_res^2

    1-loop (beyond-Zel'dovich) contributions survive recon (recon is a linear-theory
    operation) and add the full redshift-space velocity variance:
        sigma_perp^2 += sv2_1loop
        sigma_par^2  += sv2_1loop + 2f sv2_1loop_dot + f^2 sv2_1loop_ddot

    The parallel 1-loop boost differs from the naive (1+f)^2 on sv2_1loop because
    P_theta-theta at 1-loop differs from P_delta-delta at 1-loop.

    FoG is NOT added in quadrature here. FoG is a Lorentzian streaming effect,
    not Gaussian BAO damping; it enters via the BAO observable's `sigmas`
    parameter [fog = 1 / (1 + (sigmas k mu)^2 / 2)^2] separately (see VEFF_NOTES.md).
    """
    if nbar_comoving <= 0:
        raise ValueError(f"nbar_comoving must be positive, got {nbar_comoving}")

    b1 = float(b1)
    f = float(f)
    nbar_inv = 1.0 / float(nbar_comoving)
    R = float(smoothing_scale)

    k = np.geomspace(_K_DISP_MIN, _K_DISP_MAX, _NK_DISP)
    mu = np.linspace(0.0, 1.0, _NMU_DISP)
    kk, mm = np.meshgrid(k, mu, indexing="ij")  # (NK, NMU)

    pk = np.clip(pk_lin_1d(kk), 0.0, None)
    S = np.exp(-0.5 * (kk * R) ** 2)
    Pg = (b1 + f * mm**2) ** 2 * pk
    W = Pg / (Pg + nbar_inv)
    T_res = (1.0 - S * W) ** int(n_iter)

    integrand_perp = pk * T_res**2 * (1.0 - mm**2) / 2.0
    sigma_perp_sq = (
        np.trapz(np.trapz(integrand_perp, mu, axis=1), k) / (2.0 * np.pi**2)
    )

    integrand_par = pk * T_res**2 * mm**2
    sigma_par_sq = (
        (1.0 + f) ** 2
        * np.trapz(np.trapz(integrand_par, mu, axis=1), k)
        / (2.0 * np.pi**2)
    )

    # Shot-noise-induced residual displacement variance per direction.
    # The reconstructed displacement is psi_rec ~ (-i k/k^2) S(k) delta_obs/b1,
    # and the shot-noise part of delta_obs has white spectrum 1/nbar. Squared
    # and angle-averaged this contributes
    #   <psi_x^2>_shot = (1/(6 pi^2 b1^2 nbar)) * int dk S^2(k)
    # per transverse direction. It is isotropic (no RSD coherence), so the
    # parallel direction gets the same shot contribution without the (1+f)^2
    # boost that signal carries.
    sigma_shot_sq = (
        np.trapz(S[:, 0] ** 2, k) / (6.0 * np.pi**2 * b1**2 * nbar_comoving)
    )
    sigma_perp_sq += sigma_shot_sq
    sigma_par_sq += sigma_shot_sq

    sv2_1loop = float(sv2_1loop)
    sv2_1loop_dot = float(sv2_1loop_dot)
    sv2_1loop_ddot = float(sv2_1loop_ddot)
    sigma_perp_sq += sv2_1loop
    sigma_par_sq += sv2_1loop + 2.0 * f * sv2_1loop_dot + f**2 * sv2_1loop_ddot

    sigma_perp_post = np.sqrt(max(float(sigma_perp_sq), 0.0))
    sigma_par_post = np.sqrt(max(float(sigma_par_sq), 0.0))
    return sigma_perp_post, sigma_par_post


def _tinker10_b1(nu: np.ndarray, delta_vir: float = 200.0) -> np.ndarray:
    """Peak-background-split halo bias, Tinker et al. 2010 (arXiv:1001.3162) Eq. (6).

        b_h(nu) = 1 - A nu^a / (nu^a + delta_c^a) + B nu^b + C nu^c

    with nu = delta_c / sigma(M, z), delta_c = 1.686, and the coefficients'
    Delta-dependence through y = log10(Delta) (Delta = 200, mean density, by
    default). This is the `b_h(M)` the HOD integral in `_hod_halo_props`
    weights.
    """
    delta_c = 1.686
    y = np.log10(delta_vir)
    A = 1.0 + 0.24 * y * np.exp(-((4.0 / y) ** 4))
    a = 0.44 * y - 0.88
    B = 0.183
    b = 1.5
    C = 0.019 + 0.107 * y + 0.19 * np.exp(-((4.0 / y) ** 4))
    c = 2.4
    return 1.0 - A * nu**a / (nu**a + delta_c**a) + B * nu**b + C * nu**c


def _tinker08_f_sigma(sigma: np.ndarray, z: float, delta: float = 200.0) -> np.ndarray:
    """Tinker+2008 halo multiplicity function f(sigma) (arXiv:0803.2706, Eq. 3).

    Default delta=200 mean-density overdensity, i.e. spherical-overdensity
    halos as in most modern N-body analyses. Includes the mild z-evolution
    of A, a, b parameters (their Eqs. 5-8); c is z-independent.
    """
    sigma = np.asarray(sigma, dtype=np.float64)
    A0 = 0.186
    a0 = 1.47
    b0 = 2.57
    c = 1.19
    one_p_z = 1.0 + float(z)
    A = A0 * one_p_z ** (-0.14)
    a = a0 * one_p_z ** (-0.06)
    alpha = 10.0 ** (-((0.75 / np.log10(delta / 75.0)) ** 1.2))
    b = b0 * one_p_z ** (-alpha)
    return A * ((sigma / b) ** (-a) + 1.0) * np.exp(-c / sigma**2)


# Mass grid for HMF / abundance matching. 10^10 -- 10^16 M_sun/h is wide enough
# to bracket all DESI tracers (BGS galaxies ~10^12 to LRG/QSO hosts ~10^14) near
# the fiducial cosmology. Where sigma8 is very low (below ~0.3) the halos above
# 10^10 cannot supply the requested density, and `_hod_halo_props` returns the
# lower edge as M_cut; `mass_cut_at_floor` identifies those solutions.
_LOG_M_GRID_AM = np.linspace(10.0, 16.0, 256)


def mass_cut_at_floor(log_M_cut: float) -> bool:
    """Whether a `_hod_halo_props` M_cut on the default mass grid is the grid's
    lower edge rather than a solution: the halos above it hold fewer galaxies
    than the density asked for, so the returned b1 describes a sparser sample
    than the one forecast. A solved M_cut is always strictly above the edge."""
    return float(log_M_cut) <= float(_LOG_M_GRID_AM[0])


# ---------------------------------------------------------------------------
# Central/satellite HOD on a Tinker mass function and bias.
#
# The forecast cannot take b1 from a table: the BAO signal goes as b1^2 P_lin,
# and b1 itself moves with cosmology (20-27% across Omega_m 0.25-0.40). The HOD
# supplies b1, and the satellite velocity dispersion for the FoG, at every
# design point from the cosmology and the tracer's density alone.
#
# Shape parameters are tracer-type properties of galaxy formation -- they are
# cosmology-independent by construction and set once from the HOD literature
# (hod.yaml, with per-tracer justification). Cosmology enters via the HMF +
# Tinker+2010 b1 + the M_cut root-find that keeps the predicted n̄ matched to
# the data n̄. No DESI clustering result is used.
#
# Refs:
#   Zheng+07  (2007ApJ...667..760Z)       -- 5-par HOD form (LRG-ish).
#   Reid+14   (2014MNRAS.444..476R)       -- LRG HOD priors.
#   Yuan+22   (2022MNRAS.515..871Y)       -- DESI-Y1 LRG HOD.
#   Avila+20  (2020MNRAS.499.5486A)       -- ELG HMQ-type incompleteness.
#   Rocher+23 (2023JCAP...10..016R)       -- DESI ELG HOD; small f_cen.
#   Richardson+12 (2012ApJ...755...30R)   -- QSO HOD (broad central erf).
#   Smith+20  (2020MNRAS.499..269S)       -- BGS HOD.
# ---------------------------------------------------------------------------

_HOD_SHAPE_PARAMS: Dict[str, Dict[str, float]] = HOD_CONFIGS  # see hod.yaml


def _hmf_arrays(z: float, cosmo, fo, delta_vir: float,
                log_M_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray,
                                                 np.ndarray, np.ndarray, np.ndarray]:
    """Per-grid-point HMF, b1_T10, and virial sigma_v^2(M,z).

        dn/dlnM  = f(sigma) rho_m / M |d ln sigma^-1 / d ln M|   (Tinker+08)
        b1_T10   = _tinker10_b1(delta_c / sigma)
        sigma_v^2 = G M / (2 R_vir),  R_vir the physical radius at Delta

    sigma(M, z) is the CDM+baryon variance (`of="delta_cb"`): neutrinos do not
    cluster into halos, so they are kept out of the halo-formation source term
    (Castorina+14).

    Returns (M, dn_dlogM [(Mpc/h)^-3 per dex], b1_T10, sigma_v_sq_kms2, sigma).
    """
    log_M = log_M_grid
    M = 10.0 ** log_M
    rho_m_com = float(cosmo.rho_m(0.0)) * 1.0e10
    R = (3.0 * M / (4.0 * np.pi * rho_m_com)) ** (1.0 / 3.0)
    sigma = np.asarray(fo.sigma_rz(R, z, of="delta_cb"))
    sigma = np.maximum(sigma, 1.0e-30)

    f_sigma = _tinker08_f_sigma(sigma, z=z, delta=delta_vir)
    log_sigma_inv = -np.log(sigma)
    dlnsig_inv_dlnM = np.gradient(log_sigma_inv, log_M) / np.log(10.0)
    dn_dlnM = f_sigma * (rho_m_com / M) * dlnsig_inv_dlnM
    dn_dlnM = np.clip(dn_dlnM, 0.0, None)
    dn_dlogM = dn_dlnM * np.log(10.0)

    delta_c = 1.686
    nu = delta_c / sigma
    b1_T10 = _tinker10_b1(nu, delta_vir=delta_vir)

    R_vir_com = (3.0 * M / (4.0 * np.pi * delta_vir * rho_m_com)) ** (1.0 / 3.0)
    R_vir_phys = R_vir_com / (1.0 + z)
    G_Mpc_Msun = 4.30091e-9
    sigma_v_sq = G_Mpc_Msun * M / (2.0 * R_vir_phys)

    return M, dn_dlogM, b1_T10, sigma_v_sq, sigma


def _hod_halo_props(
    nbar_comoving: float,
    z: float,
    cosmo,
    fo,
    tracer_type: str,
    delta_vir: float = 200.0,
    log_M_grid: np.ndarray = _LOG_M_GRID_AM,
) -> Tuple[float, float, float, float]:
    """HOD-weighted halo properties for a tracer of given type.

    Occupation, with the shape parameters from hod.yaml (per tracer type):

        central, "erf" (Zheng+07; BGS, LRG, MIX, QSO):
            N_cen = f_cen * 0.5 [1 + erf((log M - log M_cut) / sigma_logM)]
                          * exp(-(M / M_quench)^eta_quench)
        central, "gaussian" (Avila+20 / Rocher+23; ELG, which occupy a narrow
        mass band rather than everything above a threshold):
            N_cen = f_cen * exp(-0.5 ((log M - log M_cut) / sigma_logM)^2)
            (no quenching factor: the Gaussian already suppresses high M)
        satellite (all types; not quenched -- infallers exist whether or not
        the central is):
            N_sat = 0.5 [1 + erf((log M - log M_cut_sat) / sigma_logM)]
                    * max((M - M_cut_sat) / M_1, 0)^alpha_sat

    M_quench, M_cut_sat and M_1 are fixed offsets from M_cut. M_cut is the
    only cosmology-dependent HOD quantity: it is bisected on `log_M_grid` until
    int dn/dM N_tot = `nbar_comoving` (abundance matching; n̄_pred decreases
    monotonically in M_cut). A density outside what the grid can reach pins
    M_cut to the grid edge. As the mass function moves with cosmology, M_cut
    and so b1 move with it.

    b1 is then multiplied by the tracer's `assembly_bias_factor` (decorated
    HOD, Hearin & Watson 2013): galaxies that prefer low-bias halos at fixed
    mass, as star-forming ELGs do, have a lower bias than the mass-only HOD
    gives. The factor is held constant across cosmology; hod.yaml carries the
    per-tracer value and its literature anchor.

    Returns (b1, log_M_cut, sigma_v_sq_eff_km2_s2, f_sat).

    b1 -- HOD-weighted Tinker+2010 bias = <N_tot b1>/<N_tot>.
    log_M_cut -- cosmology-dependent central cutoff mass [M_sun/h, log10].
    sigma_v_sq_eff -- f_sat * <sigma_v^2>_sat. Centrals don't contribute to FoG
        (they sit at the potential minimum); only satellites pair-up with the
        host's virial dispersion. Including the f_sat prefactor gives the
        galaxy-pair-weighted LOS dispersion that the Lorentzian FoG sees.
    f_sat -- satellite fraction, for diagnostics.
    """
    if tracer_type not in _HOD_SHAPE_PARAMS:
        raise ValueError(f"Unknown tracer_type {tracer_type!r}. "
                         f"Choices: {sorted(_HOD_SHAPE_PARAMS)}")
    params = _HOD_SHAPE_PARAMS[tracer_type]
    sigma_logM = float(params["sigma_logM"])
    f_cen = float(params["f_cen"])
    log_Mquench_over_Mcut = float(params["log_Mquench_over_Mcut"])
    eta_quench = float(params["eta_quench"])
    log_M_sat_over_Mcut = float(params["log_M_sat_over_Mcut"])
    log_M1_over_Mcut = float(params["log_M1_over_Mcut"])
    alpha_sat = float(params["alpha_sat"])
    # "erf"      = Zheng+07 rising step central (default).
    # "gaussian" = Avila+20 / Rocher+23 narrow-band central (ELGs live in a
    #              narrow halo-mass range, not above a threshold). For
    #              gaussian, log_Mcut is reinterpreted as log_Mcen (the
    #              peak occupancy mass).
    central_form = str(params.get("central_form", "erf")).lower()
    if central_form not in ("erf", "gaussian"):
        raise ValueError(f"central_form must be 'erf' or 'gaussian', got {central_form!r}")

    log_M = log_M_grid
    M, dn_dlogM, b1_T10, sigma_v_sq, _ = _hmf_arrays(
        z=z, cosmo=cosmo, fo=fo, delta_vir=delta_vir, log_M_grid=log_M)
    dlogM = log_M[1] - log_M[0]

    inv_sigma_logM = 1.0 / max(sigma_logM, 1.0e-6)

    def _occupation(log_Mcut: float) -> Tuple[np.ndarray, np.ndarray]:
        u = (log_M - log_Mcut) * inv_sigma_logM
        if central_form == "gaussian":
            # Narrow-band central: peak at log_Mcen=log_Mcut, falls off both
            # ways. No high-M quenching factor is applied -- gaussian already
            # suppresses high-M occupancy, and applying quench would double-
            # count. Quenching params are silently ignored for this form.
            N_cen_base = np.exp(-0.5 * u * u)
            quench = 1.0
        else:
            N_cen_base = 0.5 * (1.0 + erf(u))
            # High-mass quenching factor (Conroy/Wechsler-style; equivalent to
            # HMQ for star-formers). At log M >> log_Mquench, the factor -> 0.
            log_Mq = log_Mcut + log_Mquench_over_Mcut
            ratio_q = 10.0 ** ((log_M - log_Mq) * eta_quench)
            quench = np.exp(-ratio_q)
        N_cen = f_cen * N_cen_base * quench
        # Sat branch is independent of the quenching factor: cluster infallers
        # are present whether or not the central is quenched.
        log_Mcut_sat = log_Mcut + log_M_sat_over_Mcut
        u_sat = (log_M - log_Mcut_sat) * inv_sigma_logM
        sat_gate = 0.5 * (1.0 + erf(u_sat))
        M1 = 10.0 ** (log_Mcut + log_M1_over_Mcut)
        x = np.clip((M - 10.0 ** log_Mcut_sat) / M1, 0.0, None)
        N_sat = sat_gate * (x ** alpha_sat)
        return N_cen, N_sat

    def _nbar_pred(log_Mcut: float) -> float:
        N_cen, N_sat = _occupation(log_Mcut)
        return float(np.sum(dn_dlogM * (N_cen + N_sat)) * dlogM)

    # Bisection in log_Mcut: n̄_pred is monotonically decreasing in M_cut.
    lo, hi = float(log_M[0]), float(log_M[-1])
    n_lo = _nbar_pred(lo)
    n_hi = _nbar_pred(hi)
    if nbar_comoving >= n_lo:
        log_Mcut = lo
    elif nbar_comoving <= n_hi:
        log_Mcut = hi
    else:
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _nbar_pred(mid) > nbar_comoving:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1.0e-5:
                break
        log_Mcut = 0.5 * (lo + hi)

    N_cen, N_sat = _occupation(log_Mcut)
    N_tot = N_cen + N_sat
    n_tot = float(np.sum(dn_dlogM * N_tot) * dlogM)
    if n_tot <= 0.0:
        n_tot = max(nbar_comoving, 1.0e-30)

    b1 = float(np.sum(dn_dlogM * N_tot * b1_T10) * dlogM / n_tot)

    # Optional assembly-bias decoration. Standard HOD treats galaxies as
    # tracers of halo mass alone; decorated HOD (Hearin & Watson 2013) allows
    # a secondary halo property (concentration, formation time, environment)
    # to modulate galaxy occupation. For star-formers (ELGs), the literature
    # consistently finds galaxies prefer LOW-bias halos at fixed mass
    # (Hadzhiyska+22 2022MNRAS.509..501H; Yuan+22; Lin+23), giving a net
    # downward correction to the HOD-mass-only bias by ~10-25%.
    # The factor is set per tracer type in hod.yaml; defaults to 1.0 (no AB).
    assembly_bias_factor = float(params.get("assembly_bias_factor", 1.0))
    b1 *= assembly_bias_factor

    n_sat = float(np.sum(dn_dlogM * N_sat) * dlogM)
    f_sat = n_sat / n_tot
    # f_sat * <sigma_v^2>_sat collapses to <N_sat sigma_v^2>/<N_tot>.
    sigma_v_sq_eff = float(np.sum(dn_dlogM * N_sat * sigma_v_sq) * dlogM / n_tot)

    return b1, log_Mcut, sigma_v_sq_eff, f_sat


def _sigma_fog_from_sigma_v_sq(
    sigma_v_sq_km2_s2: float,
    z: float,
    cosmo,
) -> float:
    """Convert LOS velocity-dispersion^2 [(km/s)^2] to comoving Mpc/h damping scale."""
    E_z = float(cosmo.efunc(z))
    return float(np.sqrt(max(sigma_v_sq_km2_s2, 0.0)) * (1.0 + z) / (100.0 * E_z))


# =====================================================================
# Non-Gaussian covariance additions (Tier-1: bias-only, no HOD)
# =====================================================================

def _sigma_b_sq(
    cosmo,
    fo,
    z: float,
    V_survey: float,
    ) -> float:
    """Variance of the super-survey background mode, top-hat sphere approximation.

    sigma_b^2 ≈ sigma^2(R_eff, z) where R_eff = (3 V_survey / 4pi)^(1/3).
    """
    if V_survey <= 0.0:
        return 0.0
    R_eff = (3.0 * V_survey / (4.0 * np.pi)) ** (1.0 / 3.0)
    sigma_R = float(fo.sigma_rz(np.array([R_eff]), z, of="delta_cb")[0])
    return sigma_R ** 2


def _ssc_cov(
    k_centers: np.ndarray,
    ells: Tuple[int, ...],
    pk_multipoles: np.ndarray,
    sigma_b_sq: float,
    ) -> np.ndarray:
    """Super-sample covariance contribution, rank-1 outer product of response.

    C^SSC(k_i, k_j) = sigma_b^2 * R_i * R_j,
    where R_ell(k) = (68/21 - (1/3) d ln P_ell / d ln k) * P_ell(k) is the
    tree-level response (beat-coupling + dilation).

    pk_multipoles : array of shape (n_ells, n_k) with the fiducial galaxy
        multipole power spectrum on k_centers.
    """
    pk = np.asarray(pk_multipoles, dtype=np.float64)
    n_ells, n_k = pk.shape
    assert n_ells == len(ells) and n_k == len(k_centers)

    # Bail out if the theory returned non-finite or non-positive multipoles
    # (can happen at extreme cosmologies where the P_lin interpolator misbehaves).
    if not np.all(np.isfinite(pk)):
        return np.zeros((n_ells * n_k, n_ells * n_k), dtype=np.float64)

    log_k = np.log(k_centers)
    R_ell = np.empty_like(pk)
    for i in range(n_ells):
        P_i = pk[i]
        # Clamp to a positive floor so log/gradient don't blow up.
        P_clip = np.where(P_i > 0, P_i, 1.0e-30)
        dlnP_dlnk = np.gradient(np.log(P_clip), log_k)
        dlnP_dlnk = np.nan_to_num(dlnP_dlnk, nan=0.0, posinf=0.0, neginf=0.0)
        R_ell[i] = (68.0 / 21.0 - dlnP_dlnk / 3.0) * P_clip

    R_flat = R_ell.reshape(-1)  # shape (n_ells * n_k,)
    C = sigma_b_sq * np.outer(R_flat, R_flat)
    if not np.all(np.isfinite(C)):
        return np.zeros_like(C)
    return C


def _legendre(ell: int, mu: np.ndarray) -> np.ndarray:
    mu = np.asarray(mu)
    if ell == 0:
        return np.ones_like(mu)
    if ell == 2:
        return 0.5 * (3.0 * mu**2 - 1.0)
    if ell == 4:
        return (35.0 * mu**4 - 30.0 * mu**2 + 3.0) / 8.0
    raise ValueError(f"Unsupported multipole ell={ell}")


def _mu_integral_blocks(
    integrand_kmu: np.ndarray,
    mu: np.ndarray,
    ells: Tuple[int, ...],
) -> np.ndarray:
    """Integrate a k,mu integrand against L_ell(mu) L_ell'(mu) over mu in [0, 1].

    Exploits mu -> -mu parity: for integrands symmetric in mu and multipoles
    of same parity, int_{-1}^1 dmu/2 ... = int_0^1 dmu ...
    """
    leg = np.stack([_legendre(ell, mu) for ell in ells])  # (n_ells, n_mu)
    n_ells = len(ells)
    n_k = integrand_kmu.shape[0]
    out = np.empty((n_ells, n_ells, n_k), dtype=np.float64)
    for i in range(n_ells):
        for j in range(n_ells):
            weight = leg[i] * leg[j]
            out[i, j] = np.trapz(integrand_kmu * weight[None, :], mu, axis=1)
    return out


def _gaussian_mode_count(k_centers: np.ndarray, dk: float, V: float) -> np.ndarray:
    """Continuous Fourier mode count per spherical k-shell of width dk in volume V."""
    return (np.asarray(k_centers, dtype=np.float64) ** 2) * float(dk) * float(V) / (2.0 * np.pi**2)


def _diag_block_matrix(
    blocks: np.ndarray,
    factor_ll: np.ndarray,
    N_modes: np.ndarray,
    n_k: int,
    n_ells: int,
) -> np.ndarray:
    """Assemble a block matrix diagonal in k, dense in ell.

    blocks    : (n_ells, n_ells, n_k) mu-integrated integrand per (ell, ell', k)
    factor_ll : (n_ells, n_ells) prefactor 2 (2l+1)(2l'+1)
    N_modes   : (n_k,) per-bin mode count
    """
    C = np.zeros((n_ells * n_k, n_ells * n_k), dtype=np.float64)
    inv_N = 1.0 / np.maximum(N_modes, 1.0)
    for i in range(n_ells):
        for j in range(n_ells):
            diag = factor_ll[i, j] * blocks[i, j] * inv_N
            C[i * n_k:(i + 1) * n_k, j * n_k:(j + 1) * n_k] = np.diag(diag)
    return C


def _shifted_random_noise_cov(
    k_centers: np.ndarray,
    dk: float,
    ells: Tuple[int, ...],
    pk_lin_vals: np.ndarray,
    b1: float,
    f: float,
    nbar: float,
    V: float,
    alpha_rand: float,
) -> np.ndarray:
    """Post-reconstruction shot-noise boost from the shifted-random catalog.

    The reconstructed field is delta_data - delta_rand (both shifted), giving
    shot noise (1 + 1/alpha)/nbar where alpha = N_rand/N_data. Implemented as
    the analytic difference [P + (1+1/a)N]^2 - [P + N]^2 so the baseline
    Gaussian covariance from ObservablesCovarianceMatrix is not modified in
    place.
    """
    if alpha_rand <= 0 or not np.isfinite(alpha_rand):
        return np.zeros((len(k_centers) * len(ells),) * 2, dtype=np.float64)

    mu = np.linspace(0.0, 1.0, _NMU_DISP)
    mm = mu[None, :]
    Pg = (float(b1) + float(f) * mm**2) ** 2 * np.clip(pk_lin_vals, 0.0, None)[:, None]
    N_shot = 1.0 / float(nbar)
    a = float(alpha_rand)
    delta = 2.0 * Pg * N_shot / a + N_shot**2 * (2.0 / a + 1.0 / a**2)

    blocks = _mu_integral_blocks(delta, mu, ells)
    factor_ll = 2.0 * np.array(
        [[(2 * li + 1) * (2 * lj + 1) for lj in ells] for li in ells],
        dtype=np.float64,
    )
    N_modes = _gaussian_mode_count(k_centers, dk, V)
    return _diag_block_matrix(blocks, factor_ll, N_modes, len(k_centers), len(ells))


def _get_standard_tracer_bao_params(
    cfg: Dict[str, float],
    fo,
    f: float,
    pk_lin_1d,
    nbar_comoving: float,
    nbar_ang: float,
    cosmo,
    z: float,
    sv2_1loop: float = 0.0,
    sv2_1loop_dot: float = 0.0,
    sv2_1loop_ddot: float = 0.0,
    n_iter: int = 1,
    include_fog: bool = True,
    ) -> Dict[str, float]:
    """Return standard galaxy-tracer BAO nuisance parameters for Fisher forecasts.

    b1 is computed via a Zheng+07-style central/satellite HOD with tracer-type
    shape parameters (see _HOD_SHAPE_PARAMS). M_cut is solved to reproduce the
    cosmology-dependent n̄, and b1 = <N_tot b1_T10> / <N_tot>. No DESI-derived
    bias values are used. The HOD satellite branch sets the FoG via a
    satellite-weighted virial velocity dispersion.
    """
    tracer_type = str(cfg.get("tracer_type", "")).strip()
    if not tracer_type:
        raise ValueError(
            "tracer_type is required in tracers.yaml for HOD-driven forecasts."
        )
    b1, log_M_cut, sigma_v_sq_eff, _f_sat = _hod_halo_props(
        nbar_comoving=float(nbar_comoving),
        z=float(z),
        cosmo=cosmo,
        fo=fo,
        tracer_type=tracer_type,
    )

    # Interloper / catastrophic-redshift contamination: a fraction f_int of
    # catalog objects are misidentified (line confusion for ELG/QSO,
    # essentially zero for LRG/BGS). They contribute to the catalog number
    # density but carry no BAO signal at the assigned z, so the observed
    # effective bias is b1_obs = (1 - f_int) * b1_true. The Kaiser correction
    # at order f_int * f² is sub-percent and ignored. Source: Adame+24
    # Table 2 / Massara+24 / Yuan+24. f_int comes from spectroscopic
    # completeness analysis, not from σ-fitting to DESI -- policy-clean.
    f_int = float(cfg.get("f_interloper", 0.0))
    if not 0.0 <= f_int < 1.0:
        raise ValueError(f"f_interloper must be in [0, 1), got {f_int}")
    b1 = b1 * (1.0 - f_int)

    # Redshift-measurement error (instrumental). Applies to every galaxy
    # equally (no f_sat prefactor — both centrals and satellites carry
    # the same redshift uncertainty). Adds in quadrature to the
    # satellite-virial sigma_v^2. Dominant for QSO (~600 km/s from broad
    # emission lines); negligible for BGS/LRG/ELG (narrow lines).
    z_err_kms = float(cfg.get("z_error_kms", 0.0))
    sigma_v_sq_total = sigma_v_sq_eff + z_err_kms * z_err_kms

    if include_fog:
        sigma_fog = _sigma_fog_from_sigma_v_sq(sigma_v_sq_total, z=float(z), cosmo=cosmo)
    else:
        sigma_fog = 0.0

    # The reconstruction Wiener filter and shot-displacement term use the
    # b1 value DESI committed to at the analysis stage (cfg["bias_recon"]),
    # not the HOD-derived intrinsic bias. These can differ — the HOD b1
    # reflects the underlying tracer-halo relation, while bias_recon is
    # an analysis-pipeline choice (typically a round number matched to
    # the EZmocks). For Σ_post we want the value that drove DESI's actual
    # recon, since Σ_post characterizes the residual damping from that
    # specific Wiener filter.
    b1_recon = float(cfg.get("bias_recon", b1))
    sigma_perp_post, sigma_par_post = _sigma_nl_post_from_recon(
        pk_lin_1d=pk_lin_1d,
        b1=b1_recon,
        f=f,
        nbar_comoving=nbar_comoving,
        smoothing_scale=float(cfg["smoothing_scale"]),
        sv2_1loop=sv2_1loop,
        sv2_1loop_dot=sv2_1loop_dot,
        sv2_1loop_ddot=sv2_1loop_ddot,
        n_iter=n_iter,
    )
    nbar_eff = nbar_comoving
    P_N_eff = 1.0 / max(nbar_eff, 1.0e-30)
    nbar_for_footprint = nbar_ang

    return {
        "b1": b1,
        "sigmaper_post": sigma_perp_post,
        "sigmapar_post": sigma_par_post,
        "sigmas_post": sigma_fog,  # Lorentzian streaming -> BAO model `sigmas`
        "nbar_eff": nbar_eff,
        "P_N_eff": P_N_eff,
        "nbar_for_footprint": nbar_for_footprint,
    }


def _cov_to_array(obj) -> np.ndarray:
    """Covariance wrapper -> plain float64 ndarray, across desilike versions.

    ``ObservablesCovarianceMatrix`` returned a ``desilike.observables.
    ObservableCovariance`` up to commit 41f082f0 and returns an
    ``lsstypes.CovarianceMatrix`` from 9cf05866 onward. Both wrap the same
    numbers; only the accessor differs. Normalizing here keeps the rest of the
    pipeline version-agnostic and, more importantly, lets us hand a plain array
    to ``ObservablesGaussianLikelihood`` -- whose array branch is byte-for-byte
    untouched by the upgrade, unlike either wrapper branch.
    """
    for accessor in (None, "value", "view"):
        try:
            value = obj if accessor is None else getattr(obj, accessor)()
            return np.array(np.asarray(value), dtype=np.float64, copy=True)
        except (AttributeError, TypeError, ValueError):
            continue
    raise TypeError(
        f"cannot extract a covariance array from {type(obj).__name__}")


# The Fourier fit and covariance kmax of the LABELS: the generator's
# `--kmax-cov` default, the thecov kernels' grid (kmin0.01_kmax0.3) and the
# closure all read this one value. It was a literal 0.30 in four places.
LABEL_KMAX_COV = 0.30


# The coordinates `build_bao_likelihood` forecasts in.
#   theta     the data in the sampled cosmology's own coordinates, q = 1. The
#             thecov kernels are fiducial geometry, so away from the fiducial
#             the windowed covariance mixes coordinate systems (1-13% in
#             sigma).
#   fiducial  the data in DESI's fiducial coordinates, as DESI lays them out.
#             The frozen kernels are exact there; theta's spectrum is AP-remapped
#             in by the dilation q' = D_theta / D_fid at z_eff, defined for any
#             background. The cosmology is still theta: this is not a
#             cosmology held at the fiducial (bedcosmo's
#             `emulator_covariance: fiducial` is that).
COORDS = ("theta", "fiducial")

# The emulator quantity each coordinate system's windowed Fourier labels are
# stored under: defined in util, beside the checkpoint metadata that records it.
from tracer_forecast_emulator.util import FOURIER_QUANTITY  # noqa: E402,F401

_FID_COSMO_CACHE: Dict[str, object] = {}


def _fiducial_cosmo():
    """DESI's fiducial Cosmology, one instance per process (one CLASS run)."""
    if "cosmo" not in _FID_COSMO_CACHE:
        theta_fid, _ = _to_bao_cosmo_params({**PARAM_DEFAULTS, **FID_COSMOLOGY})
        _FID_COSMO_CACHE["cosmo"] = get_cosmo(("DESI", dict(theta_fid)))
    return _FID_COSMO_CACHE["cosmo"]


def fiducial_frame_dilation(cosmo, z_eff: float) -> Tuple[float, float]:
    """(q'_par, q'_per) = (D_H, D_M) of `cosmo` over DESI's fiducial at z_eff, in
    the h^-1 Mpc units desilike's template uses. Curvature and w0/wa enter through
    the background alone."""
    fid = _fiducial_cosmo()
    qpar = float(fid.efunc(z_eff) / cosmo.efunc(z_eff))
    qper = float(cosmo.comoving_angular_distance(z_eff)
                 / fid.comoving_angular_distance(z_eff))
    return qpar, qper


def ap_remap_poles(k, poles, qpar, qper, nmu=64):
    """P_0,2,4 in theta's coordinates -> the same field seen in coordinates
    dilated by (qpar, qper): P_obs(k, mu) = P(k', mu') / (qpar qper^2), with
    (k', mu') from desilike's own `ap_k_mu`.

    The FULL map, Jacobian included. Evaluating a BAO model at q' (`cov_params`)
    is not this: desilike computes the Jacobian there and no BAO model applies
    it, and 'fog-damping' moves only the wiggles.

    Linear extrapolation beyond the grid's ends: k' leaves it by up to ~1/q'.
    Holding P constant there instead moves the marginalised sigma by <= 0.8% at
    Omega_m 0.95.
    """
    from scipy.interpolate import interp1d
    from scipy.special import eval_legendre
    from desilike.theories.galaxy_clustering.base import ap_k_mu

    poles = np.asarray(poles, dtype=np.float64)
    mu, wmu = np.polynomial.legendre.leggauss(2 * nmu)
    keep = mu >= 0
    mu, wmu = mu[keep], wmu[keep]
    jac, kap, muap = (np.asarray(a, dtype=np.float64)
                      for a in ap_k_mu(np.asarray(k), mu, qpar=qpar, qper=qper))
    ells = (0, 2, 4)
    f = [interp1d(k, p, kind="linear", fill_value="extrapolate") for p in poles]
    pkmu = sum(f[i](kap) * eval_legendre(ell, muap) for i, ell in enumerate(ells)) * jac
    return np.array([(2 * ell + 1) * (pkmu * eval_legendre(ell, mu) * wmu).sum(axis=-1)
                     for ell in ells])


class FixedSmoothBAOWigglesPowerSpectrumMultipoles(DampedBAOWigglesPowerSpectrumMultipoles):
    """desilike's 'fog-damping' model with its smooth part held at a fixed AP
    dilation `smooth_q` = (qpar', qper') instead of the observed (k, mu).

    The q's still move the damped wiggles, so the AP information is the BAO
    feature's alone, as in 'fog-damping'. In fiducial coordinates the data are
    theta's whole field dilated by q', so the smooth part (no-wiggle spectrum,
    Kaiser factor, FoG) has to sit there for the model to match them at q':
    'fog-damping' leaves it at the observed k and rescales the BAO signal by
    ~q'^-1.5, and 'move-all' matches the mean but lets the q's take AP
    information from the broadband too. At smooth_q = (1, 1) this
    is 'fog-damping' exactly.

    Passed to `DampedBAOWigglesTracerPowerSpectrumMultipoles` as its `pt`, so
    the broadband, window and parameters stay desilike's.
    """

    def initialize(self, *args, smooth_q=(1.0, 1.0), **kwargs):
        super().initialize(*args, **kwargs)
        if self.model != "fog-damping":
            raise ValueError(f"model={self.model!r}; only 'fog-damping' has a fixed-smooth form")
        self.smooth_q = (float(smooth_q[0]), float(smooth_q[1]))

    def calculate(self, b1=1., dbeta=1., sigmas=0., sigmapar=9., sigmaper=6.):
        # desilike's 'fog-damping' branch, with the smooth part's (k, mu) mapped
        # by smooth_q rather than left at the observed values.
        from desilike.jax import numpy as jnp
        from desilike.theories.galaxy_clustering.base import ap_k_mu
        from desilike.theories.galaxy_clustering.bao import _interp
        super(DampedBAOWigglesPowerSpectrumMultipoles, self).calculate()
        f = dbeta * self.template.f
        _, kap, muap = self.template.ap_k_mu(self.k, self.mu)
        pknowap = _interp(self.template, "pknow_dd", kap)
        pkap = _interp(self.template, "pk_dd", kap)
        sigma_nl2 = kap**2 * (sigmapar**2 * muap**2 + sigmaper**2 * (1. - muap**2))
        damped_wiggles = (pkap - pknowap) / pknowap * jnp.exp(-sigma_nl2 / 2.)
        _, k, mu = ap_k_mu(self.k, self.mu, qpar=self.smooth_q[0], qper=self.smooth_q[1])
        pknow = _interp(self.template, "pknow_dd", k)
        fog = 1. / (1. + (sigmas * k * mu)**2 / 2.)**2.
        sk = 0.
        if self.mode == "reciso":
            sk = jnp.exp(-1. / 2. * (k * self.smoothing_radius)**2)
        pksmooth = (b1 + f * mu**2 * (1 - sk))**2 * pknow
        self.power = self.to_poles(pksmooth * fog * (1. + damped_wiggles))


class ReachBAOPowerSpectrumTemplate(BAOPowerSpectrumTemplate):
    """desilike's BAO template with its k grid extended to reach k / min_q.

    Every BAO theory that adopts a template sets its k grid to
    geomspace(..., max(1, 2 k_max), 2000), and the cubic interpolation the
    theories read it with returns NaN past the last node. P is read at k / q,
    so the grid reaches only q >= k_max / k_last, about 0.5 for the production
    window (input grid to k = 0.5, table to k = 1). In fiducial coordinates the
    Fisher sits at q' = D_theta / D_fid, which falls below that in ~2% of the
    DR1 prior box (dark energy dominating at high z), and the whole theory
    vector -- hence sigma -- came out NaN there.

    With ``min_q`` set, any k grid a theory hands the template is continued past
    its last node with the same log step until it covers
    k_last / 2 / min_q * K_REACH_MARGIN (k_last / 2 >= k_max by desilike's
    construction). Existing nodes are unchanged, and the interpolation is a
    local C1 spline, so values below the old second-to-last node are unchanged
    as well: only reads past it, which were NaN, differ. The extension lives on
    the template rather than on one theory because every theory sharing the
    template re-sets its grid when it initializes.
    """

    # desilike reads a calculator's params from a yaml beside its module; a
    # calculator class here inherits the parent's that way.
    config_fn = BAOPowerSpectrumTemplate

    # Margin for the Fisher's excursions in qpar/qper around q'.
    K_REACH_MARGIN = 1.25

    def initialize(self, *args, k=None, min_q=None, **kwargs):
        if k is not None and min_q is not None:
            k = np.asarray(k, dtype=np.float64)
            need = k[-1] / 2.0 / float(min_q) * self.K_REACH_MARGIN
            if need > k[-1]:
                step = np.log(k[-1] / k[-2])
                n_add = int(np.ceil(np.log(need / k[-1]) / step))
                k = np.concatenate([k, k[-1] * np.exp(step * np.arange(1, n_add + 1))])
        super().initialize(*args, k=k, **kwargs)


def build_bao_likelihood(
    N_tracers: float,
    theta_cosmo: Dict[str, float],
    hrdrag: float,
    tracer_bin: str = "LRG2",
    zrange: Tuple[float, float] | None = None,
    z_eff: float | None = None,
    area: float | None = None,
    resolution: int = 3,
    tracer_config: Dict[str, float] | None = None,
    data_release: str = "dr1",
    override_sigmas: Tuple[float, float] | None = None,
    n_iter: int = 1,
    include_fog: bool = True,
    float_sigma_bao: bool = True,
    kmax_cov: float | None = None,
    apmode: str = "qparqper",
    lean: bool = False,
    wmatrix=None,
    windowed_cov: bool = False,
    kernel_kmin: float = 0.01,
    cov_override: np.ndarray | None = None,
    cosmo=None,
    cov_params: Dict[str, float] | None = None,
    coords: str = "theta",
) -> Dict:
    """Build the BAO Gaussian likelihood and return it with the fiducial-value bookkeeping
    needed by downstream consumers (Fisher, MCMC, profile likelihood).

    `coords` picks the coordinates the data are forecast in (see `COORDS`).
    'fiducial' needs the windowed covariance: it is what makes the frozen kernels
    exact. Its q's are centred on q', so sigma(D)/D = sigma_q / q' (`coords_q`).

    The FKP-effective covariance volume is always applied for standard
    galaxy tracers: the geometric V_shell footprint is replaced with an
    FKP-weighted V_eff_cov computed from the `*_nz_slices.csv` n(z) shape.
    Both ``area`` and ``N_tracers`` are scaled by V_eff_cov/V_shell, so
    the cov and Fisher properly reflect the FKP-effective survey rather
    than the full geometric volume. n(z) shape is cosmology-independent;
    V_eff varies with cosmology because the comoving bin volumes do.

    Returns a dict with:
        likelihood : ObservablesGaussianLikelihood
        template   : BAOPowerSpectrumTemplate (for DH_fid, DM_fid)
        rd         : float, sound horizon in Mpc/h
        params     : dict of fiducial {b1, sigmaper, sigmapar}
        observable : TracerPowerSpectrumMultipolesObservable
    """
    # `area=None` means "look it up", matching `fourier_space._resolve_area`.
    # The old default was a hard-coded 14000.0 -- not any DESI number and ~2.4x
    # the LRG footprint. Every one of the 15 call sites overrode it, so it was a
    # trap for the next caller rather than a live bug; resolving here removes it.
    if area is None:
        from tracer_forecast_emulator.util import tracer_area as _tracer_area_lookup
        area = float(_tracer_area_lookup(tracer_bin, data_release))

    if coords not in COORDS:
        raise ValueError(f"coords={coords!r}; expected one of {COORDS}")
    if coords == "fiducial":
        # The remap acts on the windowed covariance's theory; the unwindowed and
        # lean paths have no such step, and cov_params is the wiggle-only remap
        # this replaces.
        if not windowed_cov or lean or cov_params is not None:
            raise ValueError(
                "coords='fiducial' needs windowed_cov=True, lean=False and no "
                f"cov_params (got windowed_cov={windowed_cov}, lean={lean}, "
                f"cov_params={cov_params})")

    # Load tracer-specific configuration from tracers.yaml
    # (bias, smoothing scale, z-bin, fiducial number-density range, etc.)
    cfg = get_tracer_config(tracer_bin, data_release=data_release)
    if tracer_bin == "Lya_QSO":
        # The forest is not a point tracer (measured beta_F, aliasing noise,
        # auto + cross); its forecast is bao/lya.py, not this galaxy path.
        raise NotImplementedError("Lya_QSO is forecast by bao/lya.py, not build_bao_likelihood")

    # Allow caller-side overrides of tracer config entries.
    if tracer_config is not None:
        cfg.update(tracer_config)

    # Default to tracer-bin redshift configuration if not explicitly supplied.
    if zrange is None:
        zrange = tuple(cfg["zrange"])

    # Construct DESI fiducial cosmology object and Fourier-space helper.
    # `cosmo`, if given, must be the Cosmology for `theta_cosmo`; a caller that
    # builds the same cosmology every sample (the fixed DESI-fiducial template)
    # passes one instance so its CLASS run is paid once per process.
    if cosmo is None:
        cosmo = get_cosmo(("DESI", dict(theta_cosmo)))
    fo = cosmo.get_fourier()

    if z_eff is None:
        # Cosmology-clean: derive z_eff from the (data-only) n(z) slices with
        # DESI's FKP-weighted definition, n̄V/(1+n̄P₀) per slice. Falls back to
        # the yaml cfg value only if the slices file is missing/empty.
        #
        # Reached when the caller leaves z_eff unset. config_space derives it
        # with the same function and passes it in explicitly.
        try:
            z_eff = _compute_z_eff_from_nz(
                tracer_bin=tracer_bin,
                cosmo=cosmo,
                fo=fo,
                area_deg2=float(area),
                b1=float(cfg.get("bias_recon", 2.0)),
                # z_eff moves with the sample size: the FKP weight is not
                # linear in n̄, so alpha does not cancel (see
                # util.effective_redshift). Deriving it at the file density while
                # forecasting a different N was internally inconsistent --
                # the V_eff -> n_eff root-find below already uses N.
                n_tracers=float(N_tracers),
                data_release=data_release,
            )
        except (FileNotFoundError, ValueError):
            z_eff = float(cfg["z_eff"])

    z = z_eff

    # Apply FKP V_eff rescaling using the signal-relevant galaxy power
    # P_g(k_BAO, z) = b1(z)^2 * Kaiser(z) * P_lin(k_BAO, z), evaluated per
    # redshift slice. Per-slice nbar_3d (cosmology-dependent via V_bin) drives
    # per-slice abundance matching for b1(z_i); growth suppression enters via
    # P_lin(k_BAO, z). No DESI-derived bias values used.
    nbar_3d_eff: Optional[float] = None
    v_shell_for_footprint: Optional[float] = None
    # Its only output is the n_eff injected into the footprint, which only
    # desilike's UNWINDOWED covariance reads. The windowed Fourier path (thecov
    # kernels) and the lean config path never do, yet both ran it -- per-slice HOD
    # solves and a Brent root-find, every sample.
    _need_footprint_density = not (lean or windowed_cov)
    if _need_footprint_density:
        try:
            z_mid_slice, z_edges_slice, frac_slice, _ = _load_nz_slice_fractions(
                tracer_bin, data_release=data_release)
        except FileNotFoundError as exc:
            print(f"[veff] {tracer_bin}: nz slices missing -- using V_shell. ({exc})")
        else:
            z_lo = z_edges_slice[:, 0]
            z_hi = z_edges_slice[:, 1]
            sky_frac = float(area) / 41252.96
            V_bin_slice = (4.0 / 3.0) * np.pi * (comoving_volume_chi3(cosmo, z_hi)
                                                 - comoving_volume_chi3(cosmo, z_lo)) * sky_frac
            # DESI's NX where the bin is single-tracer, N*frac/V otherwise
            # so the covariance and z_eff describe the same sample.
            # `cosmo` is the SAMPLED cosmology (l.1589), so pass it: NX is a
            # comoving density in DESI's fiducial frame and must be converted
            # into this one. Omitting it freezes n-bar at the fiducial.
            nbar_slice, _nbar_src = cov_nbar_per_slice(
                tracer_bin, frac_slice, V_bin_slice, float(N_tracers),
                data_release=data_release, cosmo=cosmo)
            if not str(_nbar_src).startswith("NX"):
                # cov_nbar_per_slice's docstring promises the fallback "says
                # so"; it returns the source string, and this is where it is
                # said.
                print(f"WARNING {tracer_bin}: covariance density fell back to "
                      f"'{_nbar_src}' instead of DESI NX -- this sigma is NOT "
                      "the production density.", file=sys.stderr, flush=True)
            tracer_type_slice = str(cfg.get("tracer_type", "")).strip()
            if not tracer_type_slice:
                raise ValueError(
                    f"tracer_type missing from tracers.yaml entry for {tracer_bin!r}."
                )
            fkp_wsq_list = []
            slice_b1_list = []
            P_g_per_slice: List[np.ndarray] = []
            for zi, ni in zip(z_mid_slice, nbar_slice):
                if ni <= 0:
                    fkp_wsq_list.append(0.0)
                    slice_b1_list.append(0.0)
                    P_g_per_slice.append(np.zeros_like(_BAO_K_GRID))
                    continue
                b1_i, _logMcut_i, _sv2_i, _fsat_i = _hod_halo_props(
                    nbar_comoving=float(ni), z=float(zi), cosmo=cosmo, fo=fo,
                    tracer_type=tracer_type_slice,
                )
                s8_d = max(float(fo.sigma8_z(zi, of="delta_cb")), 1.0e-30)
                f_z = float(fo.sigma8_z(zi, of="theta_cb")) / s8_d
                beta = f_z / max(b1_i, 1.0e-30)
                kaiser = 1.0 + 2.0 / 3.0 * beta + beta * beta / 5.0
                P_gk = (b1_i ** 2) * np.asarray(
                    _linear_pk_1d(fo, z=zi)(_BAO_K_GRID)) * kaiser
                # <f(n)> over the slice's real density distribution when the
                # randoms table has it, else f(<n>) -- see the docstring.
                _bw = _fkp_band_weight_sq_randoms(
                    tracer_bin, len(fkp_wsq_list), float(ni), P_gk,
                    data_release=data_release)
                fkp_wsq_list.append(_bw if _bw is not None
                                    else _fkp_band_weight_sq(float(ni), P_gk))
                slice_b1_list.append(float(b1_i))
                P_g_per_slice.append(P_gk)
            fkp_wsq_per_bin = np.asarray(fkp_wsq_list, dtype=np.float64)
            P_g_per_slice_arr = np.asarray(P_g_per_slice, dtype=np.float64)
            if os.environ.get("_PREP_COVAR_SLICE_DIAG") == "1":
                print(f"[slice] tracer={tracer_bin}")
                print(f"[slice]   {'z':>6} {'frac':>7} {'V_bin/V_shell':>14} "
                      f"{'nbar':>10} {'b1':>6} {'FKP²_band':>10}")
                v_shell_for_diag = float(np.sum(V_bin_slice))
                for zi, fri, Vi, ni, b1i, fk in zip(
                    z_mid_slice, frac_slice, V_bin_slice, nbar_slice,
                    slice_b1_list, fkp_wsq_list,
                ):
                    print(f"[slice]   {zi:>6.3f} {fri:>7.4f} "
                          f"{Vi/v_shell_for_diag:>14.4f} {ni:>10.3e} "
                          f"{b1i:>6.3f} {fk:>10.4f}")

            v_eff, v_shell = _compute_v_eff_fkp(
                cosmo=cosmo, area_deg2=area, tracer_bin=tracer_bin,
                fkp_weight_sq_per_bin=fkp_wsq_per_bin, data_release=data_release,
            )
            v_shell_for_footprint = float(v_shell) if v_shell > 0 else None
            # Effective 3D density n_eff such that the BAO-Fisher-band
            # average of FKP^2 at fixed n_eff and P_g(k, z_eff) matches the
            # n(z)-weighted band average that produced V_eff:
            #
            #   <FKP^2(n_eff, P_g(k, z_eff))>_band = V_eff / V_shell
            #
            # This is more accurate than a single-k_peak mapping because the
            # FKP^2(k) curve has finite width in k -- at sparse tracers with
            # small nP, the single-point mapping leaks effective volume.
            # Solved by Brent's method on the monotone band-integrated FKP^2.
            fkp_w2_avg = float(v_eff) / float(v_shell) if v_shell > 0 else 0.0
            if fkp_w2_avg > 0:
                idx_eff = int(np.argmin(np.abs(np.asarray(z_mid_slice) - z_eff)))
                n_at_zeff = float(nbar_slice[idx_eff])
                if n_at_zeff > 0:
                    b1_eff_z, _, _, _ = _hod_halo_props(
                        nbar_comoving=n_at_zeff,
                        z=float(z_mid_slice[idx_eff]),
                        cosmo=cosmo, fo=fo,
                        tracer_type=tracer_type_slice,
                    )
                else:
                    b1_eff_z = 1.0
                s8d_eff = max(float(fo.sigma8_z(z_eff, of="delta_cb")), 1.0e-30)
                f_eff = float(fo.sigma8_z(z_eff, of="theta_cb")) / s8d_eff
                beta_eff = f_eff / max(b1_eff_z, 1.0e-30)
                kaiser_eff = 1.0 + 2.0 / 3.0 * beta_eff + beta_eff * beta_eff / 5.0
                P_g_zeff = (b1_eff_z ** 2) * kaiser_eff * np.asarray(
                    _linear_pk_1d(fo, z=z_eff)(_BAO_K_GRID))

                def _band_minus_target(n_test: float) -> float:
                    return _fkp_band_weight_sq(float(n_test), P_g_zeff) - fkp_w2_avg

                # Bracket: f(0) = -fkp_w2_avg < 0; f(large) -> 1 - fkp_w2_avg > 0.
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
            else:
                nbar_3d_eff = None
            if os.environ.get("_PREP_COVAR_DIAG") == "1":
                n_avg_dbg = float(N_tracers) / max(v_shell, 1.0)
                print(
                    f"[veff] tracer={tracer_bin} V_shell={v_shell/1e9:.2f} "
                    f"V_eff_sig={v_eff/1e9:.2f} Gpc^3/h^3 "
                    f"fkp_w2_eff={fkp_w2_avg:.4f} "
                    f"n_avg={n_avg_dbg:.3g} "
                    f"n_eff_sig={float(nbar_3d_eff) if nbar_3d_eff else float('nan'):.3g}",
                    flush=True,
                )

    # Compute linear growth quantities.
    #
    # sigma8_delta  -> RMS density fluctuation amplitude
    # sigma8_theta  -> RMS velocity-divergence amplitude
    #
    # Their ratio gives the linear growth rate:
    #
    #   f(z) = dlnD / dln a
    #
    sigma8_delta = float(fo.sigma8_z(z, of="delta_cb"))
    sigma8_theta = float(fo.sigma8_z(z, of="theta_cb"))

    if sigma8_delta <= 0:
        raise ValueError(f"sigma8_delta <= 0 at z={z:.3f}: {sigma8_delta}")

    f = sigma8_theta / sigma8_delta

    # ------------------------------------------------------------------
    # SURVEY GEOMETRY
    # ------------------------------------------------------------------
    #
    # `area` is assumed to be the EFFECTIVE post-mask survey area (i.e.
    # imaging vetos, bright-star masks, extinction cuts, bad-imaging
    # regions already removed). No further f_mask rescaling is applied.
    #
    # N_tracers is the EFFECTIVE OBSERVED tracer count:
    #
    #   N_observed = f_fiber * f_zsuccess * N_target
    #
    # i.e. fiber-assignment and redshift-success efficiencies are already
    # folded in externally. The pipeline treats N_tracers as the final
    # usable catalog size.
    nbar_ang = N_tracers / area

    # ------------------------------------------------------------------
    # SURVEY VOLUME
    # ------------------------------------------------------------------

    # The physical shell volume at the sampled cosmology. This used to be a
    # `CutskyFootprint` built only to read its `.volume`, which is chi^3 and so
    # wrong for Omega_k != 0. `comoving_shell_volume` is the same float when
    # flat. A footprint object is still built, but only where desilike's
    # unwindowed covariance consumes it (below), and from this volume.
    v_survey = comoving_shell_volume(cosmo, zrange, area)

    # Convert angular tracer density into comoving number density:
    #
    #   nbar = N / V
    #
    # Units:
    #   (h/Mpc)^3
    #
    nbar_comoving = float(N_tracers) / v_survey

    # Diagnostic: dump survey/nbar for a single-sample call when debugging
    # tracer-specific discrepancies. Controlled by _PREP_COVAR_DIAG env var
    # to avoid spamming output during emulator training (parallel workers).
    if os.environ.get("_PREP_COVAR_DIAG") == "1":
        # Rough P(k=0.1) estimate for nbar*P readout at BAO scales
        try:
            pk_at_01 = float(_linear_pk_1d(fo, z=z)(np.array([0.1]))[0])
        except Exception:
            pk_at_01 = float("nan")
        nP_at_01 = nbar_comoving * pk_at_01
        print(
            f"[diag] tracer={tracer_bin} z_eff={z:.3f} "
            f"area={area:.1f} zrange=({zrange[0]:.3f},{zrange[1]:.3f}) "
            f"N_tracers={float(N_tracers):.3g} V_survey={v_survey:.3g} "
            f"nbar_3d={nbar_comoving:.3g} P(k=0.1)={pk_at_01:.3g} nP(k=0.1)={nP_at_01:.3g} "
            f"smoothing_scale={float(cfg.get('smoothing_scale', float('nan'))):.1f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # BAO DAMPING MODEL
    # ------------------------------------------------------------------

    # Linear matter power spectrum interpolator.
    pk_lin_1d = _linear_pk_1d(fo, z=z)

    # One-loop displacement variance terms entering nonlinear BAO damping.
    #
    # These encode:
    #   - density-density displacements
    #   - density-velocity coupling
    #   - velocity-velocity coupling
    #
    # and determine anisotropic nonlinear smearing.
    sv2_1loop, sv2_1loop_dot, sv2_1loop_ddot = _sigma_v_sq_1loop_rsd(pk_lin_1d)

    # Pre-reconstruction BAO damping scales:
    #
    #   Sigma_perp
    #   Sigma_parallel
    #
    # including linear + 1-loop corrections.
    sigma_perp_pre, sigma_par_pre = _sigma_nl_pre_from_pk(
        pk_lin_1d,
        f=f,
        sv2_1loop=sv2_1loop,
        sv2_1loop_dot=sv2_1loop_dot,
        sv2_1loop_ddot=sv2_1loop_ddot,
    )

    # ------------------------------------------------------------------
    # TRACER-SPECIFIC EFFECTIVE NOISE / RECONSTRUCTION MODEL
    # ------------------------------------------------------------------

    # Galaxy and QSO tracers (Lya_QSO is refused above; see bao/lya.py).
    tracer_settings = _get_standard_tracer_bao_params(
        cfg=cfg,
        fo=fo,
        f=f,
        pk_lin_1d=pk_lin_1d,
        nbar_comoving=nbar_comoving,
        nbar_ang=nbar_ang,
        cosmo=cosmo,
        z=z,
        sv2_1loop=sv2_1loop,
        sv2_1loop_dot=sv2_1loop_dot,
        sv2_1loop_ddot=sv2_1loop_ddot,
        n_iter=n_iter,
        include_fog=include_fog,
    )

    # Extract nuisance / reconstruction parameters.
    b1 = float(tracer_settings["b1"])

    sigma_perp_post = float(tracer_settings["sigmaper_post"])
    sigma_par_post = float(tracer_settings["sigmapar_post"])
    sigma_s_post = float(tracer_settings.get("sigmas_post", 0.0))

    # Optional manual override for debugging / validation studies.
    if override_sigmas is not None:
        sigma_perp_post = float(override_sigmas[0])
        sigma_par_post = float(override_sigmas[1])

    nbar_eff = float(tracer_settings["nbar_eff"])
    P_N_eff = float(tracer_settings["P_N_eff"])
    # Parameters supplied to the BAO observable model.
    # `sigmas` is the Lorentzian FoG/streaming scale (Beutler+17 form),
    # NOT added in quadrature to sigmapar -- see _sigma_nl_post_from_recon.
    params = {
        "b1": b1,
        "sigmaper": sigma_perp_post,
        "sigmapar": sigma_par_post,
        "sigmas": sigma_s_post,
    }

    # ------------------------------------------------------------------
    # APPROXIMATE SURVEY WINDOW FUNCTION EFFECT
    # ------------------------------------------------------------------

    # Finite survey geometry suppresses access to modes larger than the
    # survey coherence scale.
    #
    # Approximate the survey side length as:
    #
    #   L ~ V^(1/3)
    #
    # which gives a characteristic fundamental Fourier mode:
    #
    #   k_fund ~ 2pi / L
    #
    # Modes below this scale are strongly mixed/suppressed by the survey
    # window function and are not independently measurable.
    #
    # This is a simplified approximation to the full DESI window-function
    # convolution treatment.  [oai_citation:0‡OUP Academic](https://academic.oup.com/mnras/article-pdf/479/4/5168/25209108/sty1814.pdf?utm_source=chatgpt.com)
    L_survey = v_survey ** (1 / 3)

    # Fundamental observable Fourier mode.
    kmin_window = 2.0 * np.pi / L_survey

    # Prevent unrealistically small k_min values for huge survey volumes.
    #
    # DESI BAO analyses typically do not fit below k ~ 0.02 h/Mpc anyway.
    kmin_eff = max(0.02, kmin_window)

    # ------------------------------------------------------------------
    # BAO MODEL
    # ------------------------------------------------------------------

    # with_now: the no-wiggle (dewiggling) method. MUST be set explicitly --
    # desilike's BAOPowerSpectrumTemplate defaults to 'peakaverage', which is NOT
    # what DESI uses: the DR1 BAO template follows Wallisch (2018) (Chen et al.
    # 2024, arXiv:2402.14070 Sec. 7.4 and Sec. 8(v), which quotes a 0.02%/0.09% max
    # systematic on alpha_iso/alpha_ap from this choice).
    #
    # The distinction matters far more here than it does for DESI, because this
    # prior spans r_drag ~50-150 Mpc. 'peakaverage' averages the wiggle
    # minima/maxima *at fiducial positions rescaled by r_drag/r_drag_fid*, so it
    # assumes it already knows where the wiggles are; at r_drag ~51 Mpc (high
    # omega_cdm) that rescale is ~2.9x and the assumption breaks -- the
    # Eisenstein-Hu no-wiggle reference overshoots pk ~57x, the polynomial
    # de-trend can't flatten it, and scipy's find_peaks lands exactly on its
    # threshold. Measured consequences: sigma mislabelled ~2x (0.20 vs the 0.108
    # that wallish2018/hinton2017/savgol agree on), spurious sigma~1e6 outliers,
    # and a chaotic crash (w0 +-1e-9 flips PipelineError on/off via an unguarded
    # ik[-1] at cosmoprimo/bao_filter.py:561) that silently censored ~60% of
    # samples in those pockets. 'wallish2018' sine-transforms to real space and
    # cuts the peak, assuming nothing about peak location, and stays smooth
    # there. On ordinary cosmologies the two agree to ~0.35% median / 1.0% max.
    # The same Cosmology instance as above, not the ("DESI", theta) tuple: desilike
    # re-runs a template's initialize() each time a theory adopts it, and a tuple
    # builds a fresh Cosmology -- and a fresh CLASS run -- every time, 5-7 per
    # sample for identical parameters. An instance carries its computed engine.
    template = (ReachBAOPowerSpectrumTemplate if coords == "fiducial"
                else BAOPowerSpectrumTemplate)(
        z=z,
        fiducial=cosmo,
        apmode=apmode,
        with_now="wallish2018",
    )

    # The template stays theta's (its `fiducial` is theta's Cosmology). In
    # fiducial coordinates the data are that field as DESI lays it out, which is
    # the template at the AP dilation q' = D_theta / D_fid, so the q's are
    # centred there: the Fisher is taken at q', and sigma(D)/D = sigma_q / q'.
    coords_q = None
    if coords == "fiducial":
        _qpar_f, _qper_f = fiducial_frame_dilation(cosmo, z)
        coords_q = ({"qiso": _qpar_f ** (1.0 / 3.0) * _qper_f ** (2.0 / 3.0)}
                    if apmode == "qiso" else {"qpar": _qpar_f, "qper": _qper_f})
        params.update(coords_q)
        # P is read at k / q around q'; the template's k grid must reach that far.
        template.init.update(min_q=min(_qpar_f, _qper_f))


    if lean:
        # Config-space σ-generator path (config_space.py): only the fiducial
        # template + nuisance values are consumed downstream — the Grieb ξ-cov
        # and native ξ-theory are built there, not here. Skip the desilike
        # observable / Fourier Gaussian covariance / likelihood assembly, which
        # is ~2.2 s/cosmology of pure waste for this path (profiled). This early
        # return is inert unless lean=True, so the production Fourier pipeline is
        # byte-for-byte unchanged.
        return {
            "template": template,
            "params": params,
            "rd": hrdrag / _H_FID,
            "z_eff": z,
        }

    # BAO template matches DESI Y1/Y3 convention:
    #   - mode='recsym' : reconstructed with randoms also shifted (DESI standard).
    #     Lyα QSO is pre-recon so mode='' (no reconstruction template).
    #   - smoothing_radius per tracer from tracers.yaml (15 h^-1 Mpc for
    #     galaxy/ELG, 30 h^-1 Mpc for QSO).
    #   - model='fog-damping' : Beutler+17 model, FoG applied to the wiggles as
    #     well as the smooth part. DESI DR1's BAO model (DESI 2024 III Eq. 5)
    #     is desilike's 'standard': FoG on the smooth part only, with the
    #     wiggles' FoG and redshift-error damping inside its mock-calibrated
    #     Sigma_par. Our Sigma_par is recon theory alone and Sigma_s carries
    #     the velocity dispersion and redshift error, so 'fog-damping' puts
    #     that damping on the wiggles. With it folded into 'standard''s
    #     Sigma_par the two agree closely. Both models leave the
    #     smooth part undilated.
    # BB basis: broadband='pcs' matches DESI Adame+24 Sec. 4.3.1 (BAO baseline).
    # 'pcs' is a B-spline of order 3 (M_4 kernel) with compact support per node,
    # placed at k-nodes spaced by kp = 2π/r_drag. Unlike the polynomial 'power'
    # basis, the local kernels cannot mimic BAO-shaped oscillations, so they
    # absorb broadband without eating the BAO peak signal. This is the correct
    # choice for a pure BAO (not full-shape) analysis. The polynomial 'power'
    # basis gives artificially loose σ through BAO-signal leakage into global
    # BB terms; a ξ-space MCMC test shows the same BB-form sensitivity in
    # BGS/QSO. Note: 'pcs' alone gives a TIGHTER σ than DESI for some tracers;
    # the remaining gap is in the analytic Gaussian-only cov (no window-aware
    # RascalC terms).
    bb_kwargs = {"broadband": "pcs"}
    # In fiducial coordinates the smooth part sits at q' and only the
    # wiggles move with the q's (FixedSmoothBAOWigglesPowerSpectrumMultipoles).
    pt = ({} if coords_q is None else dict(
        pt=FixedSmoothBAOWigglesPowerSpectrumMultipoles(smooth_q=(
            (coords_q["qiso"],) * 2 if apmode == "qiso"
            else (coords_q["qpar"], coords_q["qper"])))))
    theory = DampedBAOWigglesTracerPowerSpectrumMultipoles(
        template=template,
        mode="recsym",
        smoothing_radius=float(cfg["smoothing_scale"]),
        model="fog-damping",
        **pt,
        **bb_kwargs,
    )

    # Observable power-spectrum multipoles used in the Fisher forecast. An
    # isotropic (qiso) fit uses the monopole only (DESI's BGS/QSO convention);
    # the anisotropic (qparqper) fit uses the monopole + quadrupole.
    # DESI 2024 III (arXiv:2404.03000) Table 5, "Fitting range" column for the
    # Fourier-space (FS) BAO analysis: [0.02, 0.3] h/Mpc, "Data binning"
    # 0.005 h/Mpc. Those are MEASUREMENT BIN EDGES, so the bin centres run
    # 0.0225..0.2975 -- 56 bins, which is exactly `observable.k` here.
    #
    # Cross-checked against the paper's own degrees of freedom: it quotes 15/25
    # free parameters and 41/87 dof for the 1D/2D P(k) fits, i.e. 56 and 112
    # data points. 56 = the monopole alone, 112 = monopole + quadrupole on the
    # same grid. Our fit grid matches DESI's bin for bin.
    #
    # NOT a free knob: sigma is strongly kmax-dependent (LRG1 sigma_DH runs
    # 0.8492 / 0.7278 / 0.6637 at kmax 0.20 / 0.25 / 0.30), so a different value
    # would silently rescale every forecast. It is also baked into the thecov
    # kernels, whose filenames carry kmax for that reason (util.thecov_kernel_path).
    _kmax = kmax_cov if kmax_cov is not None else LABEL_KMAX_COV
    klim = {0: [kmin_eff, _kmax, 0.005]}
    if apmode != "qiso":
        klim[2] = [kmin_eff, _kmax, 0.005]
    # `wmatrix` + `windowed_cov` must move TOGETHER (see the capitalised
    # warning in shapefit/core.py). The Fisher is F = D^T C^-1 D and needs D and
    # C to describe the SAME observable:
    #
    #   wmatrix alone  -> smoothed derivatives, UNSMOOTHED covariance. desilike's
    #                     ObservablesCovarianceMatrix has no window handling at
    #                     all, so it double-counts the window's information loss
    #                     and INFLATES sigma (shapefit LRG2: 1.38x qiso, 1.30x qap).
    #   windowed_cov alone -> the mirror image: the covariance of the convolved
    #                     band powers against derivatives of the unconvolved
    #                     ones, which makes sigma too TIGHT (BAO LRG1, measured
    #                     2026-08-25: -19.7% qpar, -13.6% qper).
    #
    # Neither is a windowed answer. Default is BOTH off, which is what this path
    # has always been -- self-consistent, with the `kmin_eff` cutoff standing in
    # for the window (see its note above).
    if bool(wmatrix is not None) != bool(windowed_cov):
        raise ValueError(
            "wmatrix and windowed_cov must be set together: "
            f"wmatrix={'set' if wmatrix is not None else 'None'}, "
            f"windowed_cov={windowed_cov}. Either combination alone pairs a "
            "covariance with derivatives describing a different observable, "
            "and biases sigma in a known direction (see the note above).")
    obs_kwargs = dict(data=params, klim=klim, theory=theory)
    if wmatrix is not None:
        obs_kwargs["wmatrix"] = wmatrix
    observable = TracerPowerSpectrumMultipolesObservable(**obs_kwargs)

    if wmatrix is not None:
        # The window's OUT grid must equal the fit grid bin for bin. A caller
        # builds the wmatrix BEFORE this function exists to define that grid
        # (windowed_cov.bao_fit_wmatrix), so the two carry independent copies of
        # (fit_kmin, kmax, dk) -- and a mismatch does NOT raise anywhere
        # downstream: it convolves onto the wrong k and silently rescales sigma.
        # Check it here, the one place that holds both.
        _xout = np.asarray(getattr(wmatrix, "xout", [None])[0], dtype=float)
        _kfit = np.arange(kmin_eff + 0.0025, _kmax, 0.005)
        if _xout.shape != _kfit.shape or not np.allclose(_xout, _kfit, atol=1e-9):
            raise ValueError(
                f"wmatrix out-grid does not match the fit grid: window has "
                f"{_xout.shape[0]} bins ({_xout[0]:.4f}..{_xout[-1]:.4f}), fit "
                f"has {_kfit.shape[0]} ({_kfit[0]:.4f}..{_kfit[-1]:.4f}). Build "
                f"it with windowed_cov.bao_fit_wmatrix(tracer, kmax={_kmax:g}) "
                f"so both sides come from the same (fit_kmin, kmax, dk).")

    # Gaussian covariance matrix model.
    if windowed_cov:
        # thecov's windowed Gaussian, from the same randoms the window matrix is
        # built from, so the two sides match by construction. Its kernels are
        # grid-specific: kmax and dk must equal the fit grid exactly, which is
        # why the BAO kernels are built at kmax=0.30 rather than reusing
        # shapefit's 0.20 set (util.thecov_kernel_path).
        from tracer_forecast_emulator.bao import windowed_cov as _wc
        _dk = 0.005
        _k_ext = np.arange(kernel_kmin + _dk / 2.0, _kmax, _dk)
        _theory_ext = DampedBAOWigglesTracerPowerSpectrumMultipoles(
            template=template, k=_k_ext, ells=(0, 2, 4), mode="recsym",
            smoothing_radius=float(cfg["smoothing_scale"]), model="fog-damping",
        )
        # `cov_params` (default none) evaluates the covariance's theory at extra
        # parameter values, e.g. the AP remap of a truth into DESI's fiducial
        # frame. It has to happen HERE, before the likelihood exists:
        # evaluating any calculator of this pipeline directly afterwards makes it a
        # new pipeline root and drops the broadband pinning and priors set below.
        # In fiducial coordinates the covariance's theory is theta's own field
        # (q = 1), mapped into fiducial coordinates in full below, not the
        # model at q'.
        _cov_eval = {**params, **(cov_params or {}),
                     **({q: 1.0 for q in coords_q} if coords_q else {})}
        _theory_ext(**{k: v for k, v in _cov_eval.items()
                       if k in {str(q) for q in _theory_ext.all_params}})
        _pk_cov = np.asarray(_theory_ext.power)
        if coords == "fiducial":
            _pk_cov = ap_remap_poles(_k_ext, _pk_cov, _qpar_f, _qper_f)
        # n_factor is this design point's density relative to DR1: the frozen
        # kernels carry DR1's shot noise otherwise (worth -67% on QSO at its
        # sparse edge).
        C_gauss_arr = np.asarray(_wc.windowed_gaussian_cov(
            tracer_bin, _pk_cov,
            ells=tuple(int(l) for l in observable.ells),
            fit_kmin=kmin_eff, kmax=_kmax, dk=_dk, kernel_kmin=kernel_kmin,
            n_factor=_nz_scale_factor(tracer_bin, N_tracers, data_release),
            analysis="bao"))
        if coords == "fiducial":
            # The data in fiducial coordinates are jac * (the model at q'), with
            # jac = 1/(qpar qper^2) the AP Jacobian no BAO model applies. Scaling
            # the covariance by 1/jac^2 is scaling every derivative by jac, and
            # unlike rescaling b1 it also holds for qiso bins, whose dbeta is
            # fixed.
            C_gauss_arr = C_gauss_arr * (_qpar_f * _qper_f ** 2) ** 2
        C_gauss_arr = 0.5 * (C_gauss_arr + C_gauss_arr.T)
    else:
        nbar_for_footprint = float(tracer_settings["nbar_for_footprint"])

        # Inject the V_eff-matched effective 3D density into the footprint.
        # The Brent root-find above solved for n_eff such that
        #
        #     <FKP^2(n_eff, P_g(k, z_eff))>_band  =  V_eff / V_shell
        #
        # so the footprint's internal FKP^2 weighting at the band-integrated
        # BAO scale reproduces V_eff exactly. The footprint takes a SIZE and a
        # VOLUME and recovers nbar_3d = size/volume, so size = n_eff × V_shell
        # (written as angular density × area) lands nbar_3d at n_eff while
        # footprint.volume stays the physical shell volume.
        # If the V_eff block did not run (missing n(z)), the upstream
        # angular density is left in place.
        if (nbar_3d_eff is not None and v_shell_for_footprint is not None
                and float(area) > 0):
            nbar_for_footprint = (
                float(nbar_3d_eff) * float(v_shell_for_footprint) / float(area)
            )

        # The footprint OBJECT is consumed only here, by desilike's unwindowed
        # covariance, so it is built only here. desilike uses it to build:
        #   - covariance normalization
        #   - effective mode counts
        #   - shot noise
        #
        # attrs are metadata only (not used directly by desilike).
        #
        # A `BaseFootprint` with the volume passed in, not a `CutskyFootprint`:
        # the latter recomputes its volume as chi^3, which disagrees with the
        # curvature-correct V_shell the density above was set from,
        # so for Omega_k != 0 desilike would recover n_eff * V_true / V_chi3.
        # Volume and shot noise are all desilike's covariance reads from a
        # footprint, and both are the same floats as CutskyFootprint's when
        # flat (size = area * angular density, as CutskyFootprint.size does).
        footprint = BaseFootprint(
            size=float(area) * float(nbar_for_footprint),
            volume=v_survey,
            attrs={
                "tracer_bin": tracer_bin,
                "bias_recon": cfg.get("bias_recon"),
                "smoothing_scale": cfg.get("smoothing_scale"),
                "nbar_comoving": nbar_comoving,
                "nbar_eff": nbar_eff,
                "P_N_eff": P_N_eff,
                "f_cosmo": f,
                "sigmaper_pre": sigma_perp_pre,
                "sigmapar_pre": sigma_par_pre,
                "sigmaper_post": sigma_perp_post,
                "sigmapar_post": sigma_par_post
            },
        )

        covariance = ObservablesCovarianceMatrix(
            observable,
            footprints=footprint,
            resolution=resolution,
        )
        C_gauss_arr = _cov_to_array(covariance(**params))

    C_full = C_gauss_arr.copy()
    cov_components: Dict[str, np.ndarray] = {"C_gauss": C_gauss_arr}
    if windowed_cov:
        # Keys kept, values zero -- see the note at the `if not windowed_cov`
        # block below for why the non-Gaussian terms are dropped when windowed.
        _z = np.zeros_like(C_gauss_arr)
        cov_components["C_SSC"] = _z.copy()
        cov_components["C_recon_shot"] = _z.copy()

    # ------------------------------------------------------------------
    # NON-GAUSSIAN COVARIANCE ADDITIONS (Tier-1: bias-only, no HOD)
    #
    #   C_total = C_gauss + C_SSC + C_recon_shot
    #
    # SSC is a rank-1 outer product (sigma_b^2 * R R^T). The recon shot-noise
    # boost replaces 1/nbar with (1 + 1/alpha)/nbar. Lyα skips this block
    # (not halo-based).
    # ------------------------------------------------------------------
    # `windowed_cov` supplies the Gaussian term ALREADY convolved, and the two
    # non-Gaussian additions below are built on the UNCONVOLVED observable grid
    # -- with `wmatrix` set, `observable.k` is the window's input grid, so they
    # do not even conform (the `_ssc_cov` assertion fires). Dropping them is not
    # a shape workaround: all four choices through the same Fisher on LRG1
    # show SSC does not survive windowing --
    #
    #     windowed Gaussian only        diag/DESI 0.936
    #     + thecov SSC (b2=g2=0)                  0.937
    #     ours unwindowed (production)            3.965
    #     DESI                                    1.000
    #
    # -- i.e. the windowed Gaussian alone is within 7% of DESI's covariance
    # while the unwindowed one is ~4x too large, and SSC moves it by 0.001.
    # `_shifted_random_noise_cov` is 0.90% of the unwindowed total on LRG1, the
    # same order. Both are recorded as zeros rather than omitted so
    # `cov_components` keeps a stable set of keys for the regress harness.
    if not windowed_cov:

        ell_tuple = tuple(int(ell) for ell in observable.ells)
        k_centers = np.asarray(observable.k[0], dtype=np.float64)
        V_survey = v_survey

        # Recover the k-bin width from the observable grid; falls back to
        # the klim spec (0.005 h/Mpc) if only one bin is present.
        if k_centers.size > 1:
            dk_bin = float(np.mean(np.diff(k_centers)))
        else:
            dk_bin = 0.005

        try:
            theory(**params)

            pk_multipoles = np.asarray(theory.power, dtype=np.float64)
            pk_lin_vals = pk_lin_1d(k_centers)

            sigma_b_sq = _sigma_b_sq(
                cosmo,
                fo,
                z,
                V_survey,
            )

            C_ssc = _ssc_cov(
                k_centers=k_centers,
                ells=ell_tuple,
                pk_multipoles=pk_multipoles,
                sigma_b_sq=sigma_b_sq,
            )

            # Shifted-random shot-noise boost: (1 + 1/alpha)/nbar instead of 1/nbar.
            C_recon_shot = _shifted_random_noise_cov(
                k_centers=k_centers,
                dk=dk_bin,
                ells=ell_tuple,
                pk_lin_vals=pk_lin_vals,
                b1=b1,
                f=f,
                nbar=nbar_comoving,
                V=V_survey,
                alpha_rand=_N_RAND_OVER_N_DATA,
            )

            if C_ssc.shape == C_full.shape:
                C_full += C_ssc
                cov_components["C_SSC"] = np.array(C_ssc, copy=True)
            if C_recon_shot.shape == C_full.shape:
                C_full += C_recon_shot
                cov_components["C_recon_shot"] = np.array(C_recon_shot, copy=True)

            # Finite-value check is sufficient: the Gaussian cov has
            # rank-deficient multipole blocks (det(C_00,C_02; C_02,C_22) = 0),
            # and SSC adds a positive rank-1 piece — any failure mode we can
            # detect reduces to NaN/inf propagation from extreme cosmologies.
            if not np.all(np.isfinite(C_full)):
                raise ValueError("Non-finite entries in augmented covariance")

        except Exception as exc:

            warnings.warn(
                f"Skipping unstable NG covariance sample: {exc}"
            )

            raise
    # Validation hook, mirroring shapefit's `build_shapefit_likelihood`:
    # substitute an externally-supplied covariance for the analytic one, holding
    # the theory, the derivatives and the marginalization fixed.
    #
    # The configuration this exists for is derivatives at dr1_map
    # with the covariance pinned at the fiducial, which is the Fisher-equivalent
    # of DESI's own setup. That cell was measurable at Fisher level by rebuilding
    # twice, but NOT in a chain: `_sweep_fourier` drives theory, synthetic mock
    # and covariance from one `theta`, so a chain could only move all three
    # together. This is the lever that separates them.
    #
    # It matters less here than on the shapefit grid -- the covariance's own
    # cosmology dependence is 0.4-0.6% against a ~16% derivative effect, where
    # shapefit has ~5% and 0.1% respectively -- so this closes a gap in what
    # CAN be run, not a known error.
    #
    # Never used by the generators (default None): every training sample must
    # carry its own self-consistent covariance.
    if cov_override is not None:
        cov_override = np.asarray(cov_override, dtype=np.float64)
        if cov_override.shape != C_full.shape:
            raise ValueError(
                f"cov_override shape {cov_override.shape} != observable "
                f"covariance shape {C_full.shape}")
        cov_components["C_analytic"] = np.array(C_full, copy=True)
        C_full = cov_override.copy()
        if not np.all(np.isfinite(C_full)):
            raise ValueError("Non-finite entries in cov_override")

    # Gaussian likelihood used for Fisher differentiation. C_full is passed as a
    # plain ndarray rather than re-wrapped in the covariance object: the data
    # vector is already in the observable's own ordering (the covariance was
    # built from this very observable), so the wrapper's xmatch/view reordering
    # is the identity here, and the array branch of ObservablesGaussianLikelihood
    # is the one path the 41f082f0 -> 4cfd6bec desilike upgrade leaves untouched.
    likelihood = ObservablesGaussianLikelihood(
        observables=observable,
        covariance=C_full,
    )

    if wmatrix is not None:
        # PIN THE BROADBAND BASIS TO THE OBSERVABLE BINS.
        #
        # desilike places `pcs` broadband nodes across the theory's OWN k-grid
        # and keeps a node only where its kernel has support there ("only keep
        # those terms that change the power spectrum", bao.py set_params). With
        # a wmatrix the theory is evaluated on the WINDOW's input grid --
        # ~1e-4 to 0.5 instead of the fit range -- and on projsin=(0, 2, 4)
        # rather than the observed ells. LRG1 measured: 16 broadband parameters
        # windowless, 33 windowed. The 17 extras are al0_7-9 and al2_7-9, whose
        # nodes sit above kmax, plus the ENTIRE al4_* family (11 of the 17) --
        # broadband for a hexadecapole the observable never fits.
        #
        # None of those is constrained by the data vector, but every one is
        # marginalised over, so they cost information: sigma inflated 1.48x /
        # 1.63x at kmax=0.30 and 1.91x / 2.08x at 0.20 (worse, since the same
        # inflated basis eats a shorter data vector), with rho(qpar, qper)
        # driven from -0.42 to -0.11 and to +0.32 respectively -- against DESI's
        # -0.461. That is what made the windowed Fourier path disagree with the
        # two independently-validated configurations (config on DESI's own xi
        # window, and unwindowed Fourier) which agree with each other to 1%.
        #
        # The reference set is taken from the same theory built on DESI's own
        # CONVOLUTION grid, so desilike's support test decides it rather than a
        # reimplementation of the node arithmetic here.
        #
        # That grid -- not the fit grid -- is the right reference. DESI 2024 III
        # Sec. 4.3.1 evaluates the unconvolved model on 0.001 < k < 0.35 h/Mpc at
        # dk=0.001 and convolves it down to the data bins, so a spline node whose
        # support lies above kmax still reaches the data through the window. Node
        # n=7 (centred 7*kp ~ 0.42, support ~[0.30, 0.54]) is exactly such a node:
        # pinning against the fit grid dropped al0_7/al2_7 and left 8 nodes per
        # multipole, where DESI carries 9.
        #
        # Verified against the paper's own parameter count: 25 free parameters for
        # the 2D P(k) fit, of which 7 are physical (alpha_iso, alpha_AP, Sigma_perp,
        # Sigma_par, Sigma_s, b1, dbeta -- the same 7 varied here), leaving 18
        # broadband = 9 per multipole for ells (0, 2). This grid reproduces 18.
        #
        # Worth 0.1% on sigma(DH) and 2.4% on sigma(DM) for LRG1; the latter moves
        # sigma(DM) onto DESI's 0.2495 to within 0.1%.
        #
        # NB the UNWINDOWED path keeps 8 per multipole and must: with no window
        # there is no leakage from k > kmax, so node 7's kernel is identically
        # zero on the data grid and varying it would be a null direction.
        _k_fit = np.arange(0.001, 0.35, 0.001)
        _ref_theory = DampedBAOWigglesTracerPowerSpectrumMultipoles(
            template=template, k=_k_fit, ells=tuple(sorted(klim)),
            mode="recsym", smoothing_radius=float(cfg["smoothing_scale"]),
            model="fog-damping", **bb_kwargs,
        )
        _keep = {str(q) for q in _ref_theory.all_params if str(q)[:2] in ("al", "bl")}
        _fixed = []
        for _p in likelihood.all_params:
            if str(_p)[:2] in ("al", "bl") and str(_p) not in _keep:
                _p.update(fixed=True)
                _fixed.append(str(_p))
        if _fixed:
            print(f"NOTE {tracer_bin}: pinned {len(_fixed)} broadband nodes with no "
                  f"support on DESI's convolution grid ({', '.join(_fixed[:4])}"
                  f"{', ...' if len(_fixed) > 4 else ''})", file=sys.stderr, flush=True)

    # Float Sigma_s (Lorentzian FoG/streaming) with a Gaussian prior centered
    # on the analytically-computed value (Tinker virial dispersion) so the
    # Fisher error on qpar/qper accounts for its marginalization. Width is
    # set generously since the analytic estimate has ~50% uncertainty.
    likelihood.all_params["sigmas"].update(
        prior={"dist": "norm", "loc": float(sigma_s_post), "scale": 2.0}
    )

    # Float the BAO damping scales with Gaussian priors centered on the
    # analytically-computed values. Widths follow DESI 2024 III Table 5, which is
    # the same for P(k) and xi: Σ_⊥ ~ N(fid, 1.0), Σ_∥ ~ N(fid, 2.0) Mpc/h
    # (desi-y1-kp's post-recon setup, bindings_fs_bao.py, carries (3, 1) and
    # (6, 2)). The data constrain Σ_⊥, so the widths move sigma by <=0.01%
    # against 2.0 on both. The CENTRES
    # stay ours (physics), not DESI's mock-fit Table 6 values. Floating Σ opens
    # the Σ–B amplitude degeneracy that is naturally present in the BAO fit.
    # Lyα QSO is pre-recon so we don't float the damping scales.
    if float_sigma_bao:
        likelihood.all_params["sigmaper"].update(
            fixed=False,
            prior={
                "dist": "norm",
                "loc": float(sigma_perp_post),
                "scale": 1.0,
            },
        )
        likelihood.all_params["sigmapar"].update(
            fixed=False,
            prior={
                "dist": "norm",
                "loc": float(sigma_par_post),
                "scale": 2.0,
            },
        )

    if apmode == "qiso":
        # A monopole-only fit has no RSD information, and DESI fixes dbeta = 1
        # whenever the quadrupole is not fitted (DESI 2024 III Table 5;
        # desi-y1-kp y1_data_fits_tools.py, keyed on the FITTED ells). desilike's
        # own auto-fix only triggers when the THEORY's ells are exactly (0,), and
        # the windowed theory is evaluated at (0, 2, 4), so dbeta stayed free on
        # that path without this (sigma_DV +0.28% BGS, +0.06% QSO). Config space
        # already drops it for qiso.
        likelihood.all_params["dbeta"].update(fixed=True)

    rd = hrdrag / _H_FID
    cov_components["C_total"] = np.array(C_full, copy=True)
    return {
        "likelihood": likelihood,
        "template": template,
        "rd": rd,
        "params": params,
        "observable": observable,
        "cov_components": cov_components,
        # Surfaced so callers can see WHICH z_eff was used -- it is derived
        # here unless pinned, and it moves with N_tracers but not with
        # cosmology (Eq. 2.1 is a fiducial-frame quantity). shapefit's
        # build_shapefit_likelihood returns it too, and the regression harness
        # records it directly instead of only through everything downstream.
        "z_eff": float(z),
        "coords": coords,
        # The q's the Fisher is centred on in fiducial coordinates (None in
        # theta's, where they are 1): sigma(D)/D = sigma_q / q'.
        "coords_q": coords_q,
    }


def _worker_init():
    """Silence noisy warnings/logging in spawned worker processes."""
    import warnings
    import logging

    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    # Defense-in-depth single-threading (the authoritative setting is in the
    # parent before Pool creation, so spawn children inherit it pre-import).
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_v, "1")
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.pop("DISPLAY", None)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_fd, 2)
    os.close(devnull_fd)


def generate_dataset(
    priors: Dict[str, Dict[str, float]],
    n_samples: int,
    tracer_bin: str = "LRG2",
    zrange: Tuple[float, float] | None = None,
    z_eff: float | None = None,
    seed: int = 0,
    sigma_clip: float = 4.0,
    workers: int = 1,
    param_defaults: Dict[str, float] | None = None,
    constraints: Dict[str, Dict] | None = None,
    area: float | None = None,     # None -> per-tracer, resolved downstream
    nz_slices_path: str | Path | None = None,
    worker_fn=None,
    make_task=None,
    maxtasksperchild: int | None = None,
    diagnostics: Dict[str, List[float]] | None = None,
    sampler: InputSampler | None = None,
    checkpoint: "GenerationCheckpoint | None" = None,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Draw inputs and run `worker_fn` on each until `n_samples` succeed;
    returns (param_names, X, y).

    Each round draws one batch of exactly the rows still needed and runs all of
    it, so the accepted set is the first batch's Latin hypercube less its
    failures, plus smaller batches that replace them. Drawing more and stopping
    at `n_samples` would keep an arbitrary subset of the strata, and with it
    little of the stratification.

    `diagnostics`: optional dict filled with one list per key, row-aligned with
    X/y, from workers that return a 4th element {name: float} (the config
    fixed-template fit's chi2_min and alpha bias). Workers returning
    3-tuples are unaffected.

    `sampler`: where the inputs come from (`InputSampler`); by default the prior
    box over `priors` with `constraints`, seeded by `seed`. With a prior-sample
    file, `diagnostics['from_cosmo_samples']` records per row whether it came
    from the file (1) or the uniform part (0).

    Rows are returned in draw order -- round by round, each round in the order
    `sampler.draw` produced it -- whatever order the pool finished them in.

    `checkpoint`: a `generation_checkpoint.GenerationCheckpoint`; finished
    attempts are written to its partial file as the run goes, and with
    `resume=True` a run continues from that file, generating only what is
    missing. A resumed run returns the same rows as an uninterrupted one,
    provided `worker_fn`'s outcome (row or failure) is a function of its input.
    """
    if constraints is None:
        constraints = CONSTRAINTS
    if sampler is None:
        sampler = InputSampler(priors, constraints, seed=seed, sigma_clip=sigma_clip)
    elif set(sampler.priors) != set(priors):
        raise ValueError(f"sampler draws {sorted(sampler.priors)}; priors are {sorted(priors)}")

    # Pluggable backend (space-agnostic engine). The caller supplies the
    # per-sample compute: fourier_space._worker_run_fisher[_sigma] or
    # config_space._worker_xi_sigma (wired by generate_covar_data.py /
    # fourier_space.main). Both the serial and parallel paths route every sample
    # through worker_fn(make_task(s)), which returns (sample, target_vals, tb_str)
    # — tb_str None on success. make_task defaults to the standard context tuple
    # the Fourier workers expect.
    if worker_fn is None:
        raise ValueError(
            "generate_dataset requires worker_fn (e.g. fourier_space._worker_run_fisher, "
            "fourier_space._worker_run_fisher_sigma, or config_space._worker_xi_sigma)."
        )
    if make_task is None:
        def make_task(s):
            return (s, tracer_bin, zrange, z_eff, param_defaults, area, nz_slices_path)

    param_names = list(priors.keys())
    if checkpoint is not None:
        checkpoint.bind({
            "n_samples": int(n_samples), "seed": int(seed), "sigma_clip": float(sigma_clip),
            "priors": priors, "constraints": constraints, "param_names": param_names,
            "tracer_bin": tracer_bin, "zrange": zrange, "z_eff": z_eff,
            "param_defaults": param_defaults, "area": area,
            "nz_slices_path": None if nz_slices_path is None else str(nz_slices_path),
            "sampler": {"seed": sampler.seed, "sigma_clip": sampler.sigma_clip,
                        "provenance": sampler.provenance},
        })
        rounds, done = checkpoint.load()
    else:
        rounds, done = [], {}

    def _record(key, result):
        """Store one finished attempt; return True if it was accepted."""
        sample, target_vals, _ = result[:3]
        if sample is None:
            done[key] = None
            return False
        n_ok[0] += 1
        extras = {k: float(v) for k, v in (result[3] if len(result) > 3 and result[3]
                                            else {}).items()}
        if "from_samples" in sample:
            extras["from_cosmo_samples"] = float(sample["from_samples"])
        done[key] = {"x": [float(sample[p]) for p in param_names],
                     "y": [float(v) for v in target_vals], "extras": extras}
        return True

    n_ok = [sum(v is not None for v in done.values())]

    def _n_accepted():
        return n_ok[0]

    def _checkpoint(force=False):
        if checkpoint is not None and (force or checkpoint.tick()):
            checkpoint.save(rounds, done)

    def _round_tasks(k):
        """Round k's draws, as (key, task) for the positions not yet attempted.
        Replaying a recorded round re-draws it to keep the sampler's state, and
        checks the draws against the inputs of the rows already accepted."""
        if k < len(rounds):
            size = rounds[k]
        else:
            size = n_samples - _n_accepted()
            if size <= 0:
                return None
            rounds.append(size)
        draws = sampler.draw(size)
        todo = []
        for i, s in enumerate(draws):
            prev = done.get((k, i), False)
            if prev is False:
                todo.append(((k, i), s))
            elif prev is not None and prev["x"] != [float(s[p]) for p in param_names]:
                raise RuntimeError(
                    f"resume: round {k} draw {i} is {[s[p] for p in param_names]}, but "
                    f"the partial file recorded {prev['x']}: the sampler no longer "
                    "reproduces the interrupted run's inputs")
        return todo

    total_attempts = 0      # this session's
    failed = 0
    printed_exception = False
    if done:
        failed = sum(v is None for v in done.values())

    pool = None
    k = 0
    try:
        if workers > 1:
            import multiprocessing as mp
            import time as _time

            ctx = mp.get_context("spawn")
            os.environ["_PREP_COVAR_WORKER"] = "1"
            # Pin each worker to a single BLAS/OpenMP thread. The compute is
            # embarrassingly parallel over samples, so N single-threaded processes
            # beat N processes each spawning a full BLAS thread pool — the latter
            # oversubscribes the cores (load >> ncores) and thrashes. Set here in the
            # parent so the spawned children inherit it before they import numpy.
            for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                       "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                os.environ[_v] = "1"
            # maxtasksperchild recycles a worker after N tasks. The full-shape
            # (shapefit) covar path leaks inside desilike/cosmoprimo at ~2 MB/s per
            # worker (~50 MB per accepted sample), so an un-recycled worker grows
            # past 4.5 GB in 10 h and a 48-wide pool OOM-killed a 251 GB box
            # overnight (2026-07-29). At maxtasksperchild=50 a worker peaks near
            # 1.7 GB and both pools hold a ~86 GB plateau, for ~12% throughput cost.
            # Default None keeps the BAO behaviour exactly as it was (workers live
            # for the whole run) — None is also Pool's own default, so the call is
            # unchanged for every existing caller.
            print(f"Using {workers} worker processes (spawn), 1 BLAS thread each"
                  + (f", recycled every {maxtasksperchild} tasks"
                     if maxtasksperchild else ""))
            pool = ctx.Pool(workers, initializer=_worker_init,
                            maxtasksperchild=maxtasksperchild)
            t_start = _time.perf_counter()
            accepted_at_start = _n_accepted()
            indexed = _IndexedWorker(worker_fn)

            while (todo := _round_tasks(k)) is not None:
                tasks = [(key, make_task(s)) for key, s in todo]
                for key, result in pool.imap_unordered(indexed, tasks):
                    total_attempts += 1
                    if not _record(key, result):
                        failed += 1
                        tb_str = result[2]
                        if tb_str is not None and not printed_exception:
                            printed_exception = True
                            print("\nFirst worker Fisher failure (showing traceback once):")
                            print(tb_str)
                    _checkpoint()

                    accepted = _n_accepted()
                    if total_attempts % 10 == 0 or accepted >= n_samples:
                        elapsed = _time.perf_counter() - t_start
                        sps = total_attempts / elapsed if elapsed > 0 else 0
                        new = accepted - accepted_at_start
                        eta = (n_samples - accepted) / (new / elapsed) if new > 0 else 0
                        print(
                            f"\r  {accepted:>6}/{n_samples} "
                            f"({100.0 * accepted / n_samples:.1f}%) "
                            f"| {failed} failed | {sps:.1f} samples/s "
                            f"| ETA {eta / 60:.1f}min",
                            end="", flush=True,
                        )
                _checkpoint(force=True)
                k += 1

            elapsed = _time.perf_counter() - t_start
            print(
                f"\nDone: {_n_accepted()} accepted, {failed} failed, "
                f"{total_attempts} attempted this session in {elapsed:.1f}s"
            )

        else:
            while (todo := _round_tasks(k)) is not None:
                for key, sample_in in todo:
                    total_attempts += 1
                    result = worker_fn(make_task(sample_in))
                    ok = _record(key, result)
                    _checkpoint()
                    if not ok:
                        failed += 1
                        tb_str = result[2]
                        if tb_str and tb_str != "non-finite target values" and not printed_exception:
                            printed_exception = True
                            print("First Fisher failure (showing traceback once):")
                            print(tb_str)
                            print(f"Failing sample: {sample_in}")
                        continue

                    accepted = _n_accepted()
                    if accepted % 10 == 0 or accepted >= n_samples:
                        rate = accepted / max(len(done), 1)
                        print(
                            f"Accepted {accepted:>6}/{n_samples}, "
                            f"failed {failed}, attempts {len(done)}, "
                            f"acceptance={100.0 * rate:.2f}%"
                        )
                _checkpoint(force=True)
                k += 1
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        if checkpoint is not None and done:
            # Also on an exception or Ctrl-C: keep what finished.
            checkpoint.save(rounds, done)

    # Draw order, not completion order: the pool finishes rows in whatever order
    # its workers do, so ordering by (round, position) is what makes a run --
    # and a resumed one -- reproducible, train/test split included.
    rows = [done[key] for key in sorted(done) if done[key] is not None]
    if diagnostics is not None:
        for row in rows:
            for name, v in row["extras"].items():
                diagnostics.setdefault(name, []).append(v)
    X = np.asarray([r["x"] for r in rows], dtype=np.float64)
    y = np.asarray([r["y"] for r in rows], dtype=np.float64)
    return param_names, X, y


class _IndexedWorker:
    """worker_fn((key, task)) -> (key, worker_fn(task)), so results coming back
    from `imap_unordered` can be put back in draw order. Picklable as long as
    worker_fn is."""

    def __init__(self, worker_fn):
        self.worker_fn = worker_fn

    def __call__(self, item):
        key, task = item
        return key, self.worker_fn(task)


