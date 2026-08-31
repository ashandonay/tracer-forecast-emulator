"""DR1 σ *reference* sources — space-agnostic. These are what the config-space
pipeline (config_space.py) and the Fourier pipeline (core.py) are each
compared against; they belong to neither frame.

  _prod_fisher_sigmas(tracer)   — production Fisher (Fourier; analytic cov + Σ
                                  priors). Thin wrapper over core.run_fisher.
  _recon_sigmas(tracer, fid)    — DESI DR1 σ_q from bao-recon stat-only .h5,
                                  converted to σ(D/rd) using OUR fiducial (D/rd).
  _read_bao_recon(tracer)       — raw σ_q (and cov) from the bao-recon file.

bao-recon is the ONLY σ reference here. `desi_data.csv`'s published σ used to be
readable through `_read_desi_csv`/`_csv_sigma`; both were dead code by S89 and
were removed, because bao-recon carries the post-marginalisation α-covariance
this pipeline is actually compared against, and offering a second, differently
defined σ under an inviting name is how the wrong one gets used.
"""
from __future__ import annotations
import os, sys, json, warnings
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import core
import fourier_space
from typing import Dict
from util import TRACER_CONFIGS, get_tracer_config, tracer_area

# ---------------------------------------------------------------------------
# Fixed analysis settings
# ---------------------------------------------------------------------------
_FID = core.FID_COSMOLOGY   # ONE definition (core); guarded below
core.assert_desi_fiducial()  # DESI's alphas are relative to THEIR fiducial
# Per-tracer footprint, resolved by `fourier_space._resolve_area`. This module
# passed a uniform 7500 until 2026-08-25, which is the same bug `e77905b` left in
# the Fourier path: config space moved onto `util.tracer_area` (DESI 2024 II
# Table 2: BGS 7473, LRG 5740, ELG 5924, QSO 7249) and the Fourier reference did
# not, so the two frames described different surveys. Kept as the documented
# nominal value; `None` is what the call sites pass.
_AREA = 7500.0
_PER_TRACER_AREA = None   # sentinel: resolve from tracers.yaml per tracer
_TRACERS = ["BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO"]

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
# reasons survive measurement (S102):
#   - BAO's alphas are ratios TO the fiducial, so the measurement frame IS the
#     fiducial. The bao-recon files carry a 2x2 alpha covariance with no model
#     attached, and `_triplet_from_recon_cov` converts it with our own fiducial
#     distances on both sides -- the comparison works because our fiducial is
#     theirs (`core.assert_desi_fiducial` now enforces that).
#   - closure: the MAP was fitted to the same measurements we score against.
#
# A FRAME argument was also offered and does NOT survive. Moving the theory
# while the thecov kernels stay frozen was supposed to mix frames expensively;
# decomposed, that residual is +0.4% (config) and -0.6% (fourier), opposite in
# sign. The fid->MAP shift is -15 to -17% and is essentially ALL derivatives --
# real physics, since Omega_m = 0.2935 gives genuinely lower BAO S/N than
# 0.3152. `hrdrag` moves sigma by exactly 0.00%, cancelling in sigma_q and
# again in the ratio to DESI. See CHANGELOG S102.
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


# Not the vendored data/dr1/ tables: this is the DESI likelihood bundle tree,
# which stays out of the repo (S89 -- it is ~3 MB of .h5 and has no in-repo copy).
_DR1_DIR = Path.home() / "data" / "desi" / "bao_dr1"
_LIK_DIR = _DR1_DIR / "likelihoods"

def _get_ntracers(tracer):
    """Delegates to util.ntracers (S80) -- see the note in bao/mcmc.py."""
    from util import ntracers
    return ntracers(tracer, "dr1")


_BAO_RECON_FILE = {
    "BGS":       "likelihood_bao-recon_stat-only_BGS_BRIGHT-21.5_GCcomb_z0.1-0.4.h5",
    "LRG1":      "likelihood_bao-recon_stat-only_LRG_GCcomb_z0.4-0.6.h5",
    "LRG2":      "likelihood_bao-recon_stat-only_LRG_GCcomb_z0.6-0.8.h5",
    "LRG3_ELG1": "likelihood_bao-recon_stat-only_LRG+ELG_LOPnotqso_GCcomb_z0.8-1.1.h5",
    "ELG2":      "likelihood_bao-recon_stat-only_ELG_LOPnotqso_GCcomb_z1.1-1.6.h5",
    "QSO":       "likelihood_bao-recon_stat-only_QSO_GCcomb_z0.8-2.1.h5",
}
# Matching stat+systematics files (same reduction, same fiducial). The σ ratio
# syst/stat-only is DESI's measured systematic budget; see DESI_SYST_INFLATION.
_BAO_RECON_SYST_FILE = {t: f.replace("stat-only", "syst") for t, f in _BAO_RECON_FILE.items()}

# DESI DR1 systematic-error inflation table + the post-emulator scaler now live in
# the dependency-free `desi_syst` module (importable without desilike), so the
# bedcosmo runtime can reuse them. Re-exported here so this stays the canonical
# reference module. Regenerate with `python desi_reference.py --regen-syst`.
from desi_syst import DESI_SYST_INFLATION, _SIGMA_KEYS, apply_desi_syst  # noqa: E402,F401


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
# Production Fisher (Fourier; analytic cov, no substitution)
# ---------------------------------------------------------------------------
def _prod_fisher_sigmas(tracer, kmax_cov=None, windowed=False):
    """Return dict with σ(DH/rd), σ(DM/rd), σ(DV/rd) from production Fisher.

    `windowed=True` convolves both the derivatives and the Gaussian covariance
    with DESI's survey window (thecov kernels + pypower wmatrix). It needs a
    cached kernel set for the tracer and raises if one is absent, rather than
    falling back -- a silent fallback is what made the unwindowed forecast look
    like a windowed one.
    """
    cfg = get_tracer_config(tracer, data_release="dr1")
    sample = {**core.PARAM_DEFAULTS, **_FID, "N_tracers": _get_ntracers(tracer)}
    _wm = None
    if windowed:
        import windowed_cov as _wc
        from util import thecov_kernel_path
        _apm = "qiso" if core.is_iso_tracer_bin(tracer, "dr1") else "qparqper"
        _kx = 0.30 if kmax_cov is None else float(kmax_cov)
        _kp = thecov_kernel_path(tracer, 1.0, 0.01, "bao", _kx)
        if not _kp.exists():
            raise FileNotFoundError(
                f"no thecov kernel for {tracer} at kmax={_kx:g}: {_kp}. "
                f"Build it with\n"
                f"  ANALYSIS=bao KMAX={_kx:g} JOBLIST=scripts/joblist_bao.tsv "
                f"./scripts/submit_nersc_kernels.sh --array=<i> --time=12:00:00\n"
                f"(ANALYSIS/KMAX are environment variables, not flags -- extra "
                f"arguments go straight to sbatch).")
        _wm = _wc.bao_fit_wmatrix(tracer, kmax=_kx, apmode=_apm)
    res = fourier_space.run_fisher(
        sample, tracer_bin=tracer,
        zrange=cfg["zrange"], z_eff=float(cfg["z_eff"]),
        area=_PER_TRACER_AREA, kmax_cov=kmax_cov,
        wmatrix=_wm, windowed_cov=bool(windowed),
    )
    # res is a dict with cov_DH/DH, cov_DH/DM, cov_DM/DM (cosmology units).
    var_DH = res["cov_DH_over_rd_DH_over_rd"]
    var_DM = res["cov_DM_over_rd_DM_over_rd"]
    cov_DHDM = res["cov_DH_over_rd_DM_over_rd"]
    sig_DH = float(np.sqrt(max(var_DH, 0.0)))
    sig_DM = float(np.sqrt(max(var_DM, 0.0)))
    _den = sig_DH * sig_DM
    rho_DH_DM = float(cov_DHDM / _den) if _den > 0 else float("nan")

    # Compute σ(DV/rd) from (DH/rd, DM/rd) cov via AP transform.
    # DV/rd = (z · (DM/rd)² · (DH/rd))^(1/3)
    # ∂ln(DV)/∂(DH/rd) = 1/3 · 1/(DH/rd); same for DM with 2/3 factor.
    # σ²(DV/rd) = (DV/rd)² · [ (1/3 · 1/(DH/rd))² var_DH + (2/3 · 1/(DM/rd))² var_DM
    #                          + 2 · (1/3 · 1/(DH/rd)) · (2/3 · 1/(DM/rd)) · cov_DHDM ]
    sample_fid = {**core.PARAM_DEFAULTS, **_FID, "N_tracers": 300_000}
    theta, hrdrag = core._to_bao_cosmo_params(sample_fid)
    apmode = "qiso" if tracer in ("BGS", "QSO") else "qparqper"
    info = core.build_bao_likelihood(
        N_tracers=_get_ntracers(tracer), theta_cosmo=theta, hrdrag=hrdrag,
        tracer_bin=tracer, zrange=cfg["zrange"], z_eff=float(cfg["z_eff"]),
        area=tracer_area(tracer, "dr1"), apmode=apmode,
    )
    tmpl = info["template"]
    DH = float(tmpl.DH_over_rd_fid)
    DM = float(tmpl.DM_over_rd_fid)
    DV = float(tmpl.DV_over_rd_fid)
    a = (1.0 / 3.0) / DH
    b = (2.0 / 3.0) / DM
    var_DV = (DV ** 2) * (a * a * var_DH + b * b * var_DM + 2.0 * a * b * cov_DHDM)
    sig_DV = float(np.sqrt(max(var_DV, 0.0)))
    return {"DH_over_rs": sig_DH, "DM_over_rs": sig_DM, "DV_over_rs": sig_DV,
            "rho_DH_DM": rho_DH_DM,
            "DH_over_rd_fid": DH, "DM_over_rd_fid": DM, "DV_over_rd_fid": DV}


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


# ---------------------------------------------------------------------------
# DESI systematic-error layer (post-emulator)
# ---------------------------------------------------------------------------
# `apply_desi_syst` (dict/array scaler) is re-exported from `desi_syst` at the top
# of this module. The per-target vector form below stays here because it needs
# `core.emulator_target_names` (desilike).

# Map emulator output names -> DESI_SYST_INFLATION keys. ρ (and anything absent)
# scales by 1.0: a per-distance σ inflation is diagonal, and ρ is scale-invariant
# (cov and σ_DH·σ_DM both pick up R_DH·R_DM), so the correlation is unchanged —
# DESI's budget measures no systematic on the DH–DM correlation itself.
_TARGET_TO_SYST_KEY = {
    "sigma_DH_over_rd": "DH_over_rs",
    "sigma_DM_over_rd": "DM_over_rs",
    "sigma_DV_over_rd": "DV_over_rs",
}


def apply_desi_syst_targets(targets, tracer_bin, data_release="dr1", ratios=None):
    """Inflate an emulator output VECTOR from σ_stat → σ_tot (new per-tracer shape).

    `targets` is in :func:`core.emulator_target_names` order for the tracer/data_release:
    isotropic ``[σ_DV]`` (scaled by R[DV]); anisotropic ``[σ_DH, σ_DM, ρ]`` (σ's
    scaled by R[DH], R[DM]; ρ passed through untouched). Diagonal, fiducial-
    calibrated, cosmology-independent — same semantics as :func:`apply_desi_syst`.
    Returns a new list. Unknown tracers / missing factors scale by 1.0 (no-op).
    """
    R = (ratios or DESI_SYST_INFLATION).get(tracer_bin, {})
    names = core.emulator_target_names(tracer_bin, data_release)
    return [float(v) * float(R.get(_TARGET_TO_SYST_KEY.get(nm, ""), 1.0))
            for nm, v in zip(names, targets)]


def compute_syst_inflation(tracer):
    """Recompute R[q] = σ(bao-recon_syst)/σ(bao-recon_stat-only) from the .h5 files
    (the (D/rd)_fid cancels in the ratio). Clamped to ≥1. Returns None if either
    file is missing."""
    unit = {"DH_over_rd_fid": 1.0, "DM_over_rd_fid": 1.0, "DV_over_rd_fid": 1.0}
    stat = _triplet_from_recon_cov(_LIK_DIR / _BAO_RECON_FILE[tracer], unit)
    syst = _triplet_from_recon_cov(_LIK_DIR / _BAO_RECON_SYST_FILE[tracer], unit)
    if any(np.isnan(stat[k]) or np.isnan(syst[k]) for k in _SIGMA_KEYS):
        return None
    R = {k: max(syst[k] / stat[k], 1.0) for k in _SIGMA_KEYS}
    if tracer in ("BGS", "QSO"):  # degenerate: single qiso factor on all three
        R = {k: R["DV_over_rs"] for k in _SIGMA_KEYS}
    return R


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="DESI reference σ utilities")
    ap.add_argument("--regen-syst", action="store_true",
                    help="recompute DESI_SYST_INFLATION from the bao-recon .h5 files and "
                         "print it as a paste-ready dict (compare against the frozen table)")
    args = ap.parse_args()
    if args.regen_syst:
        print("DESI_SYST_INFLATION = {")
        for t in _TRACERS:
            R = compute_syst_inflation(t)
            if R is None:
                print(f'    # "{t}": missing _syst or stat-only .h5 — skipped')
                continue
            frozen = DESI_SYST_INFLATION.get(t, {})
            drift = max((abs(R[k] - frozen.get(k, R[k])) for k in _SIGMA_KEYS), default=0.0)
            flag = "" if drift < 5e-4 else f"   # DRIFT {drift:.4f} vs frozen"
            cells = ", ".join(f'"{k}": {R[k]:.4f}' for k in _SIGMA_KEYS)
            print(f'    "{t}": {{{cells}}},{flag}')
        print("}")
    else:
        ap.print_help()
