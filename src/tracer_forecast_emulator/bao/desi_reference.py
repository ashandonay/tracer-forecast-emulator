"""DR1 σ *reference* sources — space-agnostic. These are what the config-space
pipeline (config_space.py) and the Fourier pipeline (core.py) are each
compared against; they belong to neither frame.

  _prod_fourier_targets(tracer)   — Fourier label generator at DR1's N (windowed).
  _prod_config_targets(tracer)   — config label generator at DR1's N.
                                  Both run the generator's own task; see below.
  _recon_sigmas(tracer, fid)    — DESI DR1 σ_q from bao-recon stat-only .h5,
                                  converted to σ(D/rd) using OUR fiducial (D/rd).
  _read_bao_recon(tracer)       — raw σ_q (and cov) from the bao-recon file.

bao-recon is the ONLY σ reference here. `desi_data.csv`'s published σ is not
read: bao-recon carries the post-marginalisation α-covariance this pipeline is
actually compared against, and offering a second, differently
defined σ under an inviting name is how the wrong one gets used.
"""
from __future__ import annotations
import os, json, warnings
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path

import h5py
import numpy as np

warnings.filterwarnings("ignore")

from tracer_forecast_emulator.bao import core
from tracer_forecast_emulator.bao import fourier_space
from typing import Dict

# ---------------------------------------------------------------------------
# Fixed analysis settings
# ---------------------------------------------------------------------------
_FID = core.FID_COSMOLOGY   # ONE definition (core); guarded below
core.assert_desi_fiducial()  # DESI's alphas are relative to THEIR fiducial
_TRACERS = ["BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO"]

# DR1's BAO-alone MAP now lives in core, beside the fiducial it must never
# be confused with; re-exported here because this is where callers look.
from tracer_forecast_emulator.bao.core import (DR1_BESTFIT, DR1_BESTFIT_DERIVED,  # noqa: F401
                  DR1_BESTFIT_CHI2, dr1_bestfit_cosmology)


# Not the vendored data/dr1/ tables: this is the DESI likelihood bundle tree,
# which stays out of the repo (~3 MB of .h5, with no in-repo copy).
_DR1_DIR = Path.home() / "data" / "desi" / "bao_dr1"
_LIK_DIR = _DR1_DIR / "likelihoods"

def _get_ntracers(tracer):
    """Delegates to util.ntracers -- see the note in bao/mcmc.py."""
    from tracer_forecast_emulator.util import ntracers
    return ntracers(tracer, "dr1")


_BAO_RECON_FILE = {
    "BGS":       "likelihood_bao-recon_stat-only_BGS_BRIGHT-21.5_GCcomb_z0.1-0.4.h5",
    "LRG1":      "likelihood_bao-recon_stat-only_LRG_GCcomb_z0.4-0.6.h5",
    "LRG2":      "likelihood_bao-recon_stat-only_LRG_GCcomb_z0.6-0.8.h5",
    "LRG3_ELG1": "likelihood_bao-recon_stat-only_LRG+ELG_LOPnotqso_GCcomb_z0.8-1.1.h5",
    "ELG2":      "likelihood_bao-recon_stat-only_ELG_LOPnotqso_GCcomb_z1.1-1.6.h5",
    "QSO":       "likelihood_bao-recon_stat-only_QSO_GCcomb_z0.8-2.1.h5",
}
# Matching stat+systematics files (same reduction, same fiducial). `survey/make_desi_syst.py`
# takes DESI's systematic covariance (`tracer_forecast_emulator.desi_syst`) from the pair.
_BAO_RECON_SYST_FILE = {t: f.replace("stat-only", "syst") for t, f in _BAO_RECON_FILE.items()}

_SIGMA_KEYS = ("DH_over_rs", "DM_over_rs", "DV_over_rs")


# ---------------------------------------------------------------------------
# DESI reference σ readers
# ---------------------------------------------------------------------------
def _read_bao_recon(tracer):
    """Return σ_q values from the bao-recon stat-only file.

    Returns a dict with keys depending on file structure:
      {'qiso': σ}                 for 1×1 file (BGS, QSO)
      {'qpar': σ, 'qper': σ}      for 2×2 file (LRG, LRG+ELG, ELG)
    Returns None if the file does not exist.
    """
    p = _LIK_DIR / _BAO_RECON_FILE[tracer]
    if not p.exists():
        return None
    with h5py.File(p, "r") as h:
        cov = np.asarray(h["covariance/value"][...])
        sigmas = np.sqrt(np.diag(cov))
        if cov.shape == (1, 1):
            return {"qiso": float(sigmas[0])}
        return {"qpar": float(sigmas[0]), "qper": float(sigmas[1])}


# ---------------------------------------------------------------------------
# Production σ -- THE LABEL GENERATORS, at DR1's N
# ---------------------------------------------------------------------------
# The closure test compares these against DESI. Both run the exact per-sample
# computation the emulator's training labels come from: the task tuple is built
# by `generate_covar_data` from its own CLI defaults, and handed to the body of
# the label worker (`fourier_space.fisher_sigma_task`, `config_space.xi_sigma_task`).
# Until 2026-09-14 this module and `comparison_plots` carried their own copies
# that called `core.build_bao_likelihood` with their own arguments -- z_eff
# pinned to tracers.yaml, Fourier UNWINDOWED by default, config's covariance
# rebuilt on a separate full likelihood -- so the closure could pass or fail
# for reasons the labels did not share. `tests/bao/test_closure_matches_labels.py`
# asserts the two agree bit-for-bit.
#
# `cosmology` moves the THEORY. The survey frame (thecov kernels, the window,
# the FKP n(z) slices) stays at the fiducial, as it does in the generator --
# that residual is 0.4-0.6%, against a ~16% derivative effect.
_LABEL_KMAX_COV = core.LABEL_KMAX_COV   # the labels' kmax; one definition, in core


# Positions in the Fourier task tuple (`generate_covar_data._backend`,
# `fourier_space.fisher_sigma_task`) of the windowing flag and the coordinates.
_TASK_WINDOWED, _TASK_COORDS = 8, 11


def _label_task(tracer, space, cosmology=None, windowed=True,
                kmax_cov=_LABEL_KMAX_COV):
    """The generator's task tuple for one sample at DR1's N and `cosmology`.

    Built through `generate_covar_data`'s own argument resolution, so any
    default the generator changes (windowing, kmax, z_eff, the fixed cosmology
    params) reaches the closure without anyone editing this. `windowed` and
    `kmax_cov` are overridable for the diagnostic series only; anything but the
    defaults is no longer the label computation. `windowed=False` is the
    unwindowed forecast, which exists only in theta's coordinates (q = 1).
    """
    from tracer_forecast_emulator.bao import generate_covar_data as gcd
    argv = ["--space", space, "--tracer-bin", tracer, "--data-release", "dr1"]
    if space == "fourier":
        argv += ["--kmax-cov", repr(float(kmax_cov))]
    args = gcd._build_arg_parser().parse_args(argv)
    zrange, z_eff, param_defaults = gcd._task_inputs(args)
    _, make_task = gcd._backend(args, zrange, z_eff, param_defaults)
    sample = {**core.resolve_cosmology(cosmology),
              "N_tracers": float(_get_ntracers(tracer))}
    task = make_task(sample)
    if space == "fourier" and not windowed:
        task = list(task)
        task[_TASK_WINDOWED], task[_TASK_COORDS] = False, "theta"
        task = tuple(task)
    return task


def _prod_fourier_targets(tracer, kmax_cov=_LABEL_KMAX_COV, windowed=True,
                        cosmology=None):
    """σ(DH/rd), σ(DM/rd), σ(DV/rd), ρ and the fiducial D/rd from the Fourier
    label generator (`generate_covar_data --space fourier`) at DR1's N, in
    DESI's fiducial coordinates.

    Windowed by default, as the labels are: thecov kernels for the covariance
    and the pypower wmatrix for the derivatives, at kmax 0.30. `windowed=False`
    or another `kmax_cov` is a diagnostic, not the label computation. A missing
    kernel raises rather than falling back -- a silent fallback is what made
    the unwindowed forecast look like a windowed one.
    """
    if kmax_cov is None:
        kmax_cov = _LABEL_KMAX_COV
    if windowed:
        from tracer_forecast_emulator.util import thecov_kernel_path
        _kx = float(kmax_cov)
        _kp = thecov_kernel_path(tracer, 1.0, 0.01, "bao", _kx)
        if not _kp.exists():
            raise FileNotFoundError(
                f"no thecov kernel for {tracer} at kmax={_kx:g}: {_kp}. "
                f"Build it with\n"
                f"  ANALYSIS=bao KMAX={_kx:g} JOBLIST=scripts/joblist_bao.tsv "
                f"./scripts/submit_nersc_kernels.sh --array=<i> --time=12:00:00\n"
                f"(ANALYSIS/KMAX are environment variables, not flags -- extra "
                f"arguments go straight to sbatch).")
    task = _label_task(tracer, "fourier", cosmology=cosmology,
                       windowed=windowed, kmax_cov=kmax_cov)
    res = fourier_space.fisher_sigma_task(task)
    sig_DH, sig_DM, sig_DV = fourier_space._cov_to_sigma_triplet(res)
    # rho as the label carries it (clipped): the worker's own projection. A qiso
    # fit has no DH-DM correlation, and its label carries none.
    rho = (float("nan") if core.is_iso_tracer_bin(tracer, "dr1") else
           fourier_space._fisher_targets_to_emulator_targets(res, tracer, "dr1")[2])
    return {"DH_over_rs": sig_DH, "DM_over_rs": sig_DM, "DV_over_rs": sig_DV,
            "rho_DH_DM": rho,
            "DH_over_rd_fid": float(res["DH_over_rd_fid"]),
            "DM_over_rd_fid": float(res["DM_over_rd_fid"]),
            "DV_over_rd_fid": float(res["DV_over_rd_fid"])}


def _prod_config_targets(tracer, cosmology=None):
    """The same quantities from the config-space label generator
    (`generate_covar_data --space config`, `XiSigmaGenerator.sigma_triplet`:
    Grieb windowed Gaussian ξ-cov on the cached Bessel basis) at DR1's N."""
    from tracer_forecast_emulator.bao import config_space
    s = config_space.xi_sigma_task(_label_task(tracer, "config",
                                               cosmology=cosmology))
    out = {k: float(s[k]) for k in ("DH_over_rs", "DM_over_rs", "DV_over_rs",
                                     "DH_over_rd_fid", "DM_over_rd_fid",
                                     "DV_over_rd_fid")}
    out["rho_DH_DM"] = float(s.get("rho_DH_DM", float("nan")))
    return out


# ---------------------------------------------------------------------------
# bao-recon σ converter
# ---------------------------------------------------------------------------
def _triplet_from_recon_cov(path, fid):
    """σ(D/rd) triplet from a bao-recon .h5 (stat-only or syst), using OUR fid (D/rd).

    1×1 (qiso): σ scales DH/DM/DV identically. 2×2 (qpar,qper): DH←qpar, DM←qper,
    and DV from the full ln-cov combination (incl. off-diagonal).
    """
    nan = {k: float("nan") for k in _SIGMA_KEYS}
    if not Path(path).exists():
        return nan
    with h5py.File(path, "r") as h:
        cov = np.atleast_2d(np.asarray(h["covariance/value"][...]))
    DH = fid["DH_over_rd_fid"]; DM = fid["DM_over_rd_fid"]; DV = fid["DV_over_rd_fid"]
    if cov.shape == (1, 1):
        s = float(np.sqrt(cov[0, 0]))
        return {"DH_over_rs": s * DH, "DM_over_rs": s * DM, "DV_over_rs": s * DV}
    sp = float(np.sqrt(cov[0, 0])); sq = float(np.sqrt(cov[1, 1]))
    var_lnDV = (cov[0, 0] / 9.0) + (4.0 * cov[1, 1] / 9.0) + (4.0 * cov[0, 1] / 9.0)
    return {"DH_over_rs": sp * DH, "DM_over_rs": sq * DM,
            "DV_over_rs": float(np.sqrt(max(var_lnDV, 0.0))) * DV}


def _recon_sigmas(tracer, fid):
    """Convert bao-recon stat-only σ_q to σ(D/rd) using OUR fid (D/rd) values."""
    return _triplet_from_recon_cov(_LIK_DIR / _BAO_RECON_FILE[tracer], fid)


def _recon_rho(tracer):
    """ρ(D_H, D_M) = ρ(qpar, qper) from the bao-recon stat-only 2×2 cov.

    DH = qpar·DH_fid and DM = qper·DM_fid are positive rescalings, so the
    correlation is identical in q- and (D/rd)-space. Returns NaN for isotropic
    (1×1) tracers, which carry no DH–DM correlation."""
    p = _LIK_DIR / _BAO_RECON_FILE[tracer]
    if not p.exists():
        return float("nan")
    with h5py.File(p, "r") as h:
        cov = np.atleast_2d(np.asarray(h["covariance/value"][...]))
    if cov.shape != (2, 2):
        return float("nan")
    denom = np.sqrt(cov[0, 0] * cov[1, 1])
    return float(cov[0, 1] / denom) if denom > 0 else float("nan")
