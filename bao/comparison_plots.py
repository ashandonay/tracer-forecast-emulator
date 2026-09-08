"""Unified BAO comparison plots — forecast σ, ξ-covariance, and theory ξ.

Three plots, selected by a positional subcommand (default: forecast):

  comparison_plots.py [forecast]   Fisher + MCMC σ vs DESI bao-recon, EITHER frame
                                   (--space config|fourier). Three stacked panels
                                   σ(DH/rd, DM/rd, DV/rd); markers = estimator×cov.
  comparison_plots.py cov          Grieb Gaussian vs DESI bundle RascalC covariance
                                   (--matrix corr|cov|both). 3×N grid: Gaussian /
                                   bundle / (Gaussian − bundle).
  comparison_plots.py theory       pipeline native ξ-theory vs bundle data (2×3).
                                   s²·ξ_ℓ: data, theory (BB=0), theory + best-fit BB.

All three share the single fiducial config_space._FID and the validated pipeline
functions (build_bao_likelihood, gaussxi_cov_on_bundle_grid, bundle_fisher_sigmas,
build_native_theory_mcmc / _predict). For the α_SN covariance analysis see
alpha_sn_check.py.

Usage (from bao/, emulator env):
    LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \
        ~/miniconda3/envs/emulator/bin/python comparison_plots.py            # forecast
    ... comparison_plots.py forecast --space fourier
    ... comparison_plots.py cov --matrix both
    ... comparison_plots.py theory
"""
from __future__ import annotations
import argparse, json, os, sys, warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import core
import config_space as cc
import fourier_space
import desi_reference as desi_ref
from util import (TRACER_CONFIGS, get_tracer_config, jeffreys, plots_dir,
                  tracer_area)
from plotting.conventions import (LW_DESI, LW_FISHER, MARKER_DESI,
                                  MARKER_FISHER, MARKER_MCMC, MS_DESI,
                                  MS_FISHER, MS_MCMC, Z_DESI, Z_ERRORBAR,
                                  Z_FISHER, Z_MCMC, area)

_TRACERS = ["BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO"]
_HERE = Path(__file__).resolve().parent

# forecast
_DISPLAY = {"LRG3_ELG1": "LRG3+ELG1"}
_QUANTITIES = [
    ("DH_over_rs", r"$\sigma(D_H/r_d)$"),
    ("DM_over_rs", r"$\sigma(D_M/r_d)$"),
    ("DV_over_rs", r"$\sigma(D_V/r_d)$"),
]
# Panels of the forecast plot. The four are DISJOINT by construction, not
# redundant: DESI publishes D_H and D_M for the anisotropic bins and D_V for the
# isotropic ones, and `_assemble` masks each source to the set its fit actually
# constrains. So D_H/D_M/rho carry LRG1, LRG2, LRG3+ELG1 and ELG2, while D_V
# carries BGS and QSO -- which are fit with a single qiso and have no DH-DM
# correlation at all. All four panels are needed for every tracer bin to appear
# somewhere; dropping D_V would silently omit the two sparse bins.
_FORECAST_PANELS = [
    ("DH_over_rs", r"$\sigma(D_H/r_d)$"),
    ("DM_over_rs", r"$\sigma(D_M/r_d)$"),
    ("DV_over_rs", r"$\sigma(D_V/r_d)$"),
    ("rho_DH_DM", r"$\rho(D_H, D_M)$"),
]
# rho is a CORRELATION, not a scale: a ratio to DESI is meaningless for it
# (DESI's is -0.461, so "10%" is 0.046 and the sign flips the interpretation).
# Relative mode therefore plots sigma as a percentage of DESI and rho as a plain
# difference, with its own band. Anything not listed here is treated as a scale.
_CORRELATION_KEYS = {"rho_DH_DM"}
_REL_BAND = {"scale": 10.0, "corr": 0.05}
_QUANT_SHORT = {"DH_over_rs": "DH/rd", "DM_over_rs": "DM/rd", "DV_over_rs": "DV/rd"}
# `rho` joined the chain output when `_reduce_sigmas` started returning it;
# without a mapping here the rho panel's MCMC points were silently NaN while
# the value sat unread in the json. Isotropic bins store nan for it (a qiso fit
# has no DH-DM correlation), which `_assemble`'s mask independently enforces.
_MCMC_KEY = {"DH_over_rs": "DH", "DM_over_rs": "DM", "DV_over_rs": "DV",
             "rho_DH_DM": "rho"}
# theory
_BB_POWERS = (0, 2)  # DESI Adame+24 broadband basis (matches the forecast BB)


def _is_sparse(tracer):
    return tracer in core._ISO_TRACERS


# ===========================================================================
# forecast — Fisher + MCMC σ vs DESI bao-recon (config or fourier frame)
# ===========================================================================
# Corrections the BAO pipeline received that a chain sweep must post-date to be
# comparable. A cached json older than the newest of these was sampled from a
# likelihood the plot no longer builds, so its markers are not the same
# experiment as the Fisher markers beside them.
_MCMC_VALID_FROM = (
    ("2026-07-16", "de-wiggling engine: peakaverage -> wallish2018"),
    ("2026-08-25", "per-tracer footprint in the Fourier sweep (was a flat 7500)"),
    ("2026-08-25", "n(z)/NX randoms rework + FKP moment vendoring"),
)


def _resolve_mcmc(name, run_dir=None, windowed=False, cosmology="fiducial"):
    """Locate a sweep's results: explicit dir, else newest matching sweep, else
    the legacy in-repo cache.

    Chains, logs and now results are RUN OUTPUT and belong in the scratch tree,
    not beside the source -- `bao/mcmc_*.json` sat untracked and unignored in a
    PUBLIC repo. shapefit's `_load_mcmc` has taken a `run_dir` all along; this
    is the BAO equivalent.

    Order:
      1. `run_dir` if given -- its MERGED json, or the per-job jsons merged here
         (the runner's own merge step can fail; one did, and the per-job files
         were the only surviving record).
      2. newest `mcmc_sweep_*` under logs_dir("bao") whose entries' recorded
         `windowed` flag matches what is being plotted. Matching on that flag
         matters: an unwindowed sweep dropped into a windowed plot is exactly
         the mislabelling this module used to avoid by showing no series at all.
      3. `_HERE / name`, announced -- old caches keep working but say so.
    """
    space = "config" if "config" in name else "fourier"

    def _merge(d):
        out = {}
        for f in sorted(d.glob(f"mcmc_{space}_*.json")):
            if f.name.endswith("_MERGED.json"):
                continue
            raw = json.loads(f.read_text())
            for t, covs in raw.items():
                if t == "_meta":
                    out.setdefault("_meta", covs); continue
                for cov, entry in covs.items():
                    out.setdefault(t, {}).setdefault(cov, {}).update(entry)
        return out

    def _read(d):
        m = d / f"mcmc_{space}_MERGED.json"
        return json.loads(m.read_text()) if m.exists() else _merge(d)

    if run_dir is not None:
        d = Path(run_dir)
        if not d.is_dir():
            raise SystemExit(f"--mcmc-dir {d} is not a directory")
        raw = _read(d)
        if not raw:
            raise SystemExit(f"--mcmc-dir {d} holds no mcmc_{space}_*.json")
        print(f"  MCMC from {d}", flush=True)
        return raw

    # ACCUMULATE across sweeps, newest first, rather than taking the newest
    # alone. A series is routinely split: the config sweeps were run one
    # covariance at a time (20260826_175834 is bundle-only, ..._174313 is
    # gaussxi-only), so "newest sweep wins" silently dropped every gaussxi
    # point and left half the plot NaN. Newer entries win per (tracer, cov,
    # seed); `_load_mcmc` flags staleness per entry, which is what makes
    # combining sweeps safe to do and visible when it happens.
    from util import logs_dir
    raw, srcs = {}, []
    for d in sorted(Path(logs_dir("bao")).glob("mcmc_sweep_*"), reverse=True):
        got = _read(d)
        flags = {(e.get("_meta") or {}).get("windowed")
                 for t, covs in got.items() if t != "_meta"
                 for e in covs.values()}
        # S103b: match the COSMOLOGY too. A dr1_map sweep carries the same
        # `windowed` flag and a newer timestamp, so matching on windowed alone
        # would silently serve it to every plot with nothing recording the
        # swap. Entries predating the stamp are treated as fiducial, which is
        # what they are -- nothing could run elsewhere before --cosmology.
        cosms = {(e.get("_meta") or {}).get("cosmology", "fiducial")
                 for t, covs in got.items() if t != "_meta"
                 for e in covs.values()}
        if not got or flags != {bool(windowed)} or cosms != {cosmology}:
            continue
        used = False
        for t, covs in got.items():
            if t == "_meta":
                raw.setdefault("_meta", covs); continue
            for cov, entry in covs.items():
                dst = raw.setdefault(t, {}).setdefault(cov, {})
                for k, v in entry.items():
                    if k not in dst:          # newest sweep wins
                        dst[k] = v
                        used = used or k != "_meta"
        if used:
            srcs.append(d.name)
    if srcs:
        print(f"  MCMC from {logs_dir('bao')}: {', '.join(srcs)}", flush=True)
        return raw

    p = _HERE / name
    if p.exists():
        print(f"  MCMC from the LEGACY in-repo cache {p.name} -- no sweep in "
              f"{logs_dir('bao')} matches windowed={bool(windowed)}", flush=True)
        return json.loads(p.read_text())
    return {}


def _load_mcmc(name, run_dir=None, windowed=False, cosmology="fiducial"):
    """Load a combined MCMC seed-sweep json, returning {} if absent.

    Reports staleness PER (tracer, cov) from the `_meta` each sweep stamps,
    not from the file's mtime. A partial re-run merges into an existing cache,
    so one file-level date would claim currency over entries it never touched --
    and after such a merge an mtime check goes quiet precisely when the file has
    become MORE mixed, which is the wrong way round.

    Warns rather than refuses: a stale sweep is still the only MCMC available
    for that cell. It just must not be read as a check on the Fisher beside it.
    """
    raw = _resolve_mcmc(name, run_dir=run_dir, windowed=windowed,
                        cosmology=cosmology)
    if not raw:
        return {}
    import datetime as _dt
    newest = max(_dt.date.fromisoformat(d) for d, _ in _MCMC_VALID_FROM)
    stale, undated = [], []
    for t, covs in raw.items():
        if t == "_meta" or not isinstance(covs, dict):
            continue
        for cov, entry in covs.items():
            if not isinstance(entry, dict):
                continue
            gen = (entry.get("_meta") or {}).get("generated")
            if gen is None:
                undated.append(f"{t}/{cov}")
            elif _dt.date.fromisoformat(gen) < newest:
                stale.append(f"{t}/{cov} ({gen})")
    if stale or undated:
        print(f"WARNING {name}: entries predating a pipeline correction "
              f"(newest {newest}):", flush=True)
        for d, why in _MCMC_VALID_FROM:
            print(f"          {d}  {why}", flush=True)
        if stale:
            print(f"          STALE   : {', '.join(stale)}", flush=True)
        if undated:
            print(f"          UNDATED : {', '.join(undated)}  "
                  f"(pre-provenance; re-run to stamp)", flush=True)
        print(f"          Re-run those cells before treating them as a "
              f"cross-check on the Fisher series.", flush=True)
    return raw


def _mcmc_sweep(tracer, mcmc_raw, which):
    """MCMC σ as mean ± σ-of-σ over the seed sweep stored in the combined json.
    mcmc_raw[tracer][which] = {seed: {DH,DM,DV,rho}}. `which` is the cov label
    (config: gaussxi/bundle; fourier: analytic/bundle). Same schema for both
    spaces, so one helper serves both."""
    per_seed = {k: v for k, v in mcmc_raw.get(tracer, {}).get(which, {}).items()
                if k != "_meta"}
    point, err = {}, {}
    for q in _MCMC_KEY:
        vals = [s[_MCMC_KEY[q]] for s in per_seed.values()
                if s.get(_MCMC_KEY[q]) is not None and np.isfinite(s.get(_MCMC_KEY[q]))]
        point[q] = float(np.mean(vals)) if vals else float("nan")
        err[q] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return point, err


def _fourier_bundle_fisher(tracer, kmax_cov=None):
    """Fisher with the DESI bundle ξ-cov substituted as the Fourier precision
    (precision = Mᵀ cov_ξ⁻¹ M, M = W·H_Hankel — same path as mcmc --space fourier --cov bundle)."""
    from mcmc import _load_bundle, _build_M, _precision_from_cov_xi

    cfg = get_tracer_config(tracer, data_release="dr1")
    apmode = "qiso" if _is_sparse(tracer) else "qparqper"
    theta, hrdrag = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **cc._FID})
    info = core.build_bao_likelihood(
        N_tracers=desi_ref._get_ntracers(tracer), theta_cosmo=theta, hrdrag=hrdrag,
        tracer_bin=tracer, zrange=cfg["zrange"], z_eff=float(cfg["z_eff"]),
        area=tracer_area(tracer, "dr1"), apmode=apmode, kmax_cov=kmax_cov)
    lik = info["likelihood"]
    lik(**info["params"])

    obs = info["observable"]
    cov_xi, W, th_ells, th_s = _load_bundle(tracer)
    k = np.asarray(obs.k[0], dtype=np.float64)
    dk = float(np.mean(np.diff(k)))
    pipe_ells = [int(l) for l in obs.ells]
    M = _build_M(W, th_ells, th_s, pipe_ells, k, dk)
    prec = _precision_from_cov_xi(cov_xi, M)
    lik.precision = np.asarray(prec, dtype=np.float64)
    if hasattr(lik, "_precision_input"):
        lik._precision_input = lik.precision.copy()
    if hasattr(lik, "precision_hartlap2007"):
        lik.precision_hartlap2007 = lik.precision.copy()

    F_q = fourier_space._q_fisher_from_bao_likelihood_info(info)
    try:
        cov_q = np.linalg.inv(F_q)
    except np.linalg.LinAlgError:
        cov_q = np.linalg.pinv(F_q, rcond=1e-12)

    tmpl = info["template"]
    DH, DM, DV = (float(tmpl.DH_over_rd_fid), float(tmpl.DM_over_rd_fid),
                  float(tmpl.DV_over_rd_fid))
    J = np.array([[DH], [DM]]) if apmode == "qiso" else np.diag([DH, DM])
    cov_phys = J @ cov_q @ J.T
    # rho travels with the sigmas here too, from the same 2x2. Undefined for a
    # qiso fit, whose cov_phys is rank one (DH and DM are one parameter).
    _dd = np.sqrt(max(cov_phys[0, 0], 0.0) * max(cov_phys[1, 1], 0.0)) \
        if cov_phys.shape == (2, 2) else 0.0
    _rho = float(cov_phys[0, 1] / _dd) if (apmode != "qiso" and _dd > 0) else float("nan")
    s = fourier_space._cov_to_sigma_triplet({
        "cov_DH_over_rd_DH_over_rd": cov_phys[0, 0],
        "cov_DH_over_rd_DM_over_rd": cov_phys[0, 1],
        "cov_DM_over_rd_DM_over_rd": cov_phys[1, 1],
        "DH_over_rd_fid": DH, "DM_over_rd_fid": DM, "DV_over_rd_fid": DV})
    return {"DH_over_rs": s[0], "DM_over_rs": s[1], "DV_over_rs": s[2],
            "rho_DH_DM": _rho,
            "DH_over_rd_fid": DH, "DM_over_rd_fid": DM, "DV_over_rd_fid": DV}


# DESI's own k-space covariance: the full-shape spectrum bundle. Available for
# the five bins BAO shares with the full-shape analysis -- there is no combined
# LRG+ELG bundle, that split being BAO-only -- and only to k=0.1975, which is why
# using it forces the whole plot onto kmax=0.20.
#
# It is PRE-RECONSTRUCTION, so it is not the covariance a post-recon BAO forecast
# wants. It is here because the alternative is worse: the `bundle` series
# projects DESI's post-recon XI covariance into k via M^T cov_xi^-1 M, and
# README.md:230 records that projection as lossy. Measured at kmax=0.20, against
# DESI's published sigma_q:
#
#     covariance                    LRG1        LRG2        ELG2
#     analytic                 1.40/1.18   1.23/0.98   0.83/0.81
#     DESI k-space (this)      1.10/1.27   0.96/1.06   1.20/1.36
#     DESI xi, M-projected     1.90/1.82   1.74/1.55   1.59/1.62
#
# and on rho the projection pins -0.341 for every tracer regardless of input,
# where this one gives -0.478/-0.411/-0.501 against DESI's -0.461 on LRG1. So the
# recon mismatch costs less than the projection loss does, which is consistent
# with the shifted-random shot term being ~1% of the analytic total.
_FS_KCOV_SAMPLE = {
    "BGS": "BGS_BRIGHT-21.5_GCcomb_z0.1-0.4",
    "LRG1": "LRG_GCcomb_z0.4-0.6",
    "LRG2": "LRG_GCcomb_z0.6-0.8",
    "ELG2": "ELG_LOPnotqso_GCcomb_z1.1-1.6",
    "QSO": "QSO_GCcomb_z0.8-2.1",
}
_FS_KCOV_KMAX = 0.20


def _fs_kcov_fisher(tracer):
    """Fisher sigmas with DESI's full-shape k-space covariance substituted."""
    import h5py
    if tracer not in _FS_KCOV_SAMPLE:
        return {q: float("nan") for q, _ in _FORECAST_PANELS}
    path = (Path.home() / "data" / "desi" / "bao_dr1" / "likelihoods"
            / f"likelihood_spectrum-poles-rotated_syst-hod_"
              f"{_FS_KCOV_SAMPLE[tracer]}_thetacut0.05.h5")
    if not path.exists():
        return {q: float("nan") for q, _ in _FORECAST_PANELS}
    cfg = get_tracer_config(tracer, data_release="dr1")
    apmode = "qiso" if _is_sparse(tracer) else "qparqper"
    theta, hrdrag = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **cc._FID})
    info = core.build_bao_likelihood(
        N_tracers=desi_ref._get_ntracers(tracer), theta_cosmo=theta, hrdrag=hrdrag,
        tracer_bin=tracer, zrange=cfg["zrange"], z_eff=float(cfg["z_eff"]),
        area=tracer_area(tracer, "dr1"), apmode=apmode, kmax_cov=_FS_KCOV_KMAX)
    info["likelihood"](**info["params"])
    with h5py.File(path, "r") as h:
        C = np.asarray(h["covariance/value"][...])
    C = 0.5 * (C + C.T)
    n = np.asarray(info["likelihood"].covariance).shape[0]
    if C.shape[0] != n:
        # A qiso bin fits the monopole only, so its data vector is half the
        # bundle's; take the l=0 block rather than guessing at a reshape.
        if C.shape[0] == 2 * n:
            C = C[:n, :n]
        else:
            return {q: float("nan") for q, _ in _FORECAST_PANELS}
    info["likelihood"].precision = np.linalg.inv(C)
    F_q = np.atleast_2d(fourier_space._q_fisher_from_bao_likelihood_info(info))
    cov_q = np.linalg.inv(F_q)
    tmpl = info["template"]
    DH, DM, DV = (float(tmpl.DH_over_rd_fid), float(tmpl.DM_over_rd_fid),
                  float(tmpl.DV_over_rd_fid))
    J = np.array([[DH], [DM]]) if apmode == "qiso" else np.diag([DH, DM])
    cov_phys = J @ cov_q @ J.T
    _dd = (np.sqrt(max(cov_phys[0, 0], 0.0) * max(cov_phys[1, 1], 0.0))
           if cov_phys.shape == (2, 2) else 0.0)
    rho = float(cov_phys[0, 1] / _dd) if (apmode != "qiso" and _dd > 0) else float("nan")
    sg = fourier_space._cov_to_sigma_triplet({
        "cov_DH_over_rd_DH_over_rd": cov_phys[0, 0],
        "cov_DH_over_rd_DM_over_rd": cov_phys[0, 1],
        "cov_DM_over_rd_DM_over_rd": cov_phys[1, 1],
        "DH_over_rd_fid": DH, "DM_over_rd_fid": DM, "DV_over_rd_fid": DV})
    return {"DH_over_rs": sg[0], "DM_over_rs": sg[1], "DV_over_rs": sg[2],
            "rho_DH_DM": rho}


def _gather_config(mcmc_dir=None, cosmology="fiducial"):
    mcmc_raw = _load_mcmc("mcmc_config.json", run_dir=mcmc_dir,
                          cosmology=cosmology)
    out = {}
    for t in _TRACERS:
        print(f"== {t} (config) ==", flush=True)
        cfg = get_tracer_config(t, data_release="dr1")
        apmode = "qiso" if _is_sparse(t) else "qparqper"
        # `cosmology` MUST reach the Fisher and the MCMC together, as in
        # `_gather_fourier`. This built `info` at the module-level _FID and
        # called both `bundle_fisher_sigmas` and `gaussxi_cov_on_bundle_grid`
        # with no cosmology=, so --cosmology moved the CHAINS alone and pinned
        # the Fisher to the fiducial -- the S102/S144 mismatch, in the frame
        # every config plot reads (forecast AND score). `info` and `cosmology`
        # must also agree with each other: `gaussxi_cov_on_bundle_grid` takes
        # its P(k) from `info` and its n(z) slices from `cosmology`, and its
        # docstring requires both or neither.
        theta, hrdrag = core._to_bao_cosmo_params(
            {**core.PARAM_DEFAULTS, **core.resolve_cosmology(cosmology)})
        info = core.build_bao_likelihood(
            N_tracers=cc._get_ntracers(t), theta_cosmo=theta, hrdrag=hrdrag,
            tracer_bin=t, zrange=cfg["zrange"], z_eff=float(cfg["z_eff"]),
            area=tracer_area(t, "dr1"), apmode=apmode)
        info["likelihood"](**info["params"])
        bundle = cc.load_bundle(t)

        fisher_bun = cc.bundle_fisher_sigmas(t, cosmology=cosmology)
        _, Cg = cc.gaussxi_cov_on_bundle_grid(t, info, bundle,
                                              cosmology=cosmology)
        fisher_ana = cc.bundle_fisher_sigmas(t, cov_override=Cg,
                                             cosmology=cosmology)
        recon = desi_ref._recon_sigmas(t, fisher_bun)
        # rho travels with the sigmas: `bundle_fisher_sigmas` already returns it
        # and DESI's comes from the same bao-recon 2x2 the sigmas do, so the
        # panel has the same provenance as the other two.
        recon["rho_DH_DM"] = desi_ref._recon_rho(t)
        mcmc_ana, mcmc_ana_err = _mcmc_sweep(t, mcmc_raw, "gaussxi")
        mcmc_bun, mcmc_bun_err = _mcmc_sweep(t, mcmc_raw, "bundle")
        out[t] = _assemble(t, recon, fisher_ana, mcmc_ana, fisher_bun,
                           mcmc_bun, mcmc_ana_err, mcmc_bun_err)
    return out


def _has_bao_kernel(tracer, kmax_cov=None):
    """Is there a cached thecov kernel for this tracer on the BAO fit grid?"""
    from util import thecov_kernel_path
    return thecov_kernel_path(
        tracer, 1.0, 0.01, "bao",
        0.30 if kmax_cov is None else float(kmax_cov)).exists()


def _gather_fourier(desi_kcov=False, m_projected=False, windowed=False,
                    mcmc_dir=None, cosmology="fiducial"):
    # The windowed and unwindowed series are DIFFERENT chains and live in
    # different caches. Loading the unwindowed one into a windowed plot is the
    # mislabelling this block used to avoid by dropping the series entirely.
    mcmc_raw = _load_mcmc("mcmc_fourier_windowed.json" if windowed
                          else "mcmc_fourier.json",
                          run_dir=mcmc_dir, windowed=windowed,
                          cosmology=cosmology)
    out = {}
    for t in _TRACERS:
        print(f"== {t} (fourier) ==", flush=True)
        # --desi-kcov forces EVERY Fisher series onto the substitute's own
        # k range. DESI's full-shape covariance stops at k=0.1975 and the BAO
        # default is 0.30, so leaving the others at 0.30 would compare a
        # 36-bin fit against 56-bin fits -- worth 13-40% on sigma on its own
        # (measured), which would swamp the covariance difference this series
        # exists to show. The MCMC series cannot follow, its chains being run
        # at the default range, so they are dropped rather than mixed in.
        _kmax = _FS_KCOV_KMAX if desi_kcov else None
        # `--windowed` convolves the analytic series with DESI's window. It is
        # opt-in and hard-fails on a missing kernel: the default series is
        # UNWINDOWED, and for a long time this plot showed it while the numbers
        # quoted alongside it came from a separate windowed probe.
        _nanq = ("DH_over_rs", "DM_over_rs", "DV_over_rs", "rho_DH_DM")
        _nan = {q: float("nan") for q in _nanq}
        if windowed and not _has_bao_kernel(t, _kmax):
            # DROPPED, not downgraded. Falling back to the unwindowed forecast
            # here is precisely the failure this flag exists to prevent: it
            # would put an unwindowed marker in a plot labelled windowed.
            print(f"   no thecov kernel -- {t} DROPPED from the windowed "
                  f"series (build it to include it)", flush=True)
            fisher_ana = {q: float("nan") for q in _nanq}
            fisher_ana.update({"DH_over_rd_fid": float("nan"),
                               "DM_over_rd_fid": float("nan"),
                               "DV_over_rd_fid": float("nan")})
        else:
            # `cosmology` MUST reach the Fisher and the MCMC together. Moving
            # one alone pairs a Fisher at the fiducial with chains somewhere
            # else, which is the mismatch S102 is about.
            fisher_ana = desi_ref._prod_fisher_sigmas(t, kmax_cov=_kmax,
                                                      windowed=windowed,
                                                      cosmology=cosmology)
        # `_recon_sigmas` reads DESI's own covariance and only borrows the
        # fiducial distances, so a dropped tracer still gets its DESI row.
        recon = desi_ref._recon_sigmas(
            t, fisher_ana if np.isfinite(fisher_ana.get("DH_over_rd_fid", np.nan))
            else desi_ref._prod_fisher_sigmas(t, kmax_cov=_kmax,
                                              cosmology=cosmology))
        recon["rho_DH_DM"] = desi_ref._recon_rho(t)
        # The `bundle` series is DESI's covariance, but DESI measured BAO in
        # CONFIGURATION space -- there is no post-recon P(k) bundle to
        # substitute. Reaching the Fourier frame at all needs
        # M^T cov_xi^-1 M, and that projection is not a small correction:
        # measured at a matched kmax=0.20 it overshoots DESI by 64-80% on every
        # sigma and distorts rho by +0.084, where either real covariance lands
        # within 25%. So it is off by default here and the plot carries only
        # what it can defend. `--m-projected` restores it for reproducing the
        # earlier view. The CONFIG frame keeps its bundle series unconditionally:
        # `bundle_fisher_sigmas` reads bundle["cov"] directly, in the space it
        # was measured, with no transform at all.
        fisher_bun = (_fourier_bundle_fisher(t, kmax_cov=_kmax) if m_projected
                      else {q: float("nan") for q in ("DH_over_rs", "DM_over_rs",
                                                      "DV_over_rs", "rho_DH_DM")})
        if desi_kcov:
            mcmc_ana, mcmc_ana_err = dict(_nan), {k: 0.0 for k in _nan}
            mcmc_bun, mcmc_bun_err = dict(_nan), {k: 0.0 for k in _nan}
        else:
            # Windowed chains now exist (6 tracers x 5 seeds, marg-linear,
            # 2026-08-30/31) and are read from their OWN cache above, so the
            # series is no longer dropped. It was blanked while `mcmc.py` had
            # no windowing path, to stop unwindowed chains sitting in a
            # windowed plot as if they belonged there.
            mcmc_ana, mcmc_ana_err = _mcmc_sweep(t, mcmc_raw, "analytic")
            mcmc_bun, mcmc_bun_err = (_mcmc_sweep(t, mcmc_raw, "bundle")
                                      if m_projected
                                      else (dict(_nan), {k: 0.0 for k in _nan}))
        out[t] = _assemble(t, recon, fisher_ana, mcmc_ana, fisher_bun,
                           mcmc_bun, mcmc_ana_err, mcmc_bun_err)
        if desi_kcov:
            k = _fs_kcov_fisher(t)
            for q in ("DH_over_rs", "DM_over_rs", "DV_over_rs", "rho_DH_DM"):
                if q in _MASKED_FOR.get(t, ()):
                    k[q] = float("nan")
            out[t]["fisher_kcov"] = k
            out[t]["fisher_kcov_err"] = {q: 0.0 for q in k}
    return out


_MASKED_FOR = {}


def _assemble(t, recon, fisher_ana, mcmc_ana, fisher_bun, mcmc_bun,
              mcmc_ana_err, mcmc_bun_err):
    sparse = _is_sparse(t)
    # A qiso fit has no DH-DM correlation to report, so rho joins DH/DM in the
    # isotropic mask rather than being silently absent.
    mask = (["DH_over_rs", "DM_over_rs", "rho_DH_DM"] if sparse
            else ["DV_over_rs"])
    _MASKED_FOR[t] = tuple(mask)
    for src in (recon, fisher_ana, mcmc_ana, fisher_bun, mcmc_bun,
                mcmc_ana_err, mcmc_bun_err):
        for q in mask:
            src[q] = float("nan")
        # Sources that never carried rho (the MCMC sweeps read DH/DM/DV only)
        # get NaN rather than a KeyError at plot time.
        src.setdefault("rho_DH_DM", float("nan"))
    d = {"recon": recon, "fisher_ana": fisher_ana, "mcmc_ana": mcmc_ana,
         "fisher_bun": fisher_bun, "mcmc_bun": mcmc_bun,
         "mcmc_ana_err": mcmc_ana_err, "mcmc_bun_err": mcmc_bun_err,
         "sparse": sparse}
    for nm in ("recon", "fisher_ana", "mcmc_ana", "fisher_bun", "mcmc_bun"):
        s = d[nm]
        print(f"  {nm:<11} DH={s['DH_over_rs']:.4f}  DM={s['DM_over_rs']:.4f}  DV={s['DV_over_rs']:.4f}")
    return d


def _print_table(data, space):
    print(f"\n=== DR1 {space}-space σ: Fisher(Fa/Fb) + MCMC(Ma/Mb) vs DESI (D) ===")
    header = (f"  {'tracer':<11} {'q':<6} {'σ_Fa':>8} {'σ_Ma':>8} {'σ_Fb':>8} "
              f"{'σ_Mb':>8} {'σ_D':>8} {'Fa/D':>6} {'Ma/D':>6} {'Fb/D':>6} {'Mb/D':>6}")
    print(header); print("  " + "-" * (len(header) - 2))
    for t in _TRACERS:
        d = data[t]
        for q, _ in _QUANTITIES:
            sD = d["recon"][q]
            if not np.isfinite(sD):
                continue
            sFa, sMa = d["fisher_ana"][q], d["mcmc_ana"][q]
            sFb, sMb = d["fisher_bun"][q], d["mcmc_bun"][q]
            r = lambda x: x / sD if sD > 0 else np.nan
            print(f"  {t:<11} {_QUANT_SHORT[q]:<6} {sFa:>8.4f} {sMa:>8.4f} "
                  f"{sFb:>8.4f} {sMb:>8.4f} {sD:>8.4f} "
                  f"{r(sFa):>6.3f} {r(sMa):>6.3f} {r(sFb):>6.3f} {r(sMb):>6.3f}")


def _plot_forecast(data, out_path, space, relative=False, windowed=False):
    """Fisher + MCMC against DESI bao-recon: colour = covariance, shape = estimator.

    `relative` plots the deviation from DESI instead of the value, because the
    absolute panels cannot be read as an error -- each panel's marker gap is in
    its own units, so equal gaps mean different percentages and the panels are
    not comparable by eye. DESI becomes the zero line, every scale panel shares
    one axis. No per-series mean is drawn: these bins differ in density and
    redshift, so an average over them can sit near zero purely by cancellation
    between tracer types and reads as agreement that no bin actually has.

    Scale and correlation are handled differently on purpose: sigma is shown as
    a percentage of DESI, rho as a plain difference. A ratio for rho would be
    meaningless -- DESI's is -0.461, so "10%" is 0.046 and a sign flip inverts
    the reading.
    """
    tracers = list(_TRACERS)
    display = [_DISPLAY.get(t, t) for t in tracers]
    x = np.arange(len(tracers), dtype=float)
    # color = cov (analytic blue, bundle orange); shape = estimator, per
    # plotting.conventions.
    c_ana, c_bun, c_kcov = "tab:blue", "tab:orange", "tab:green"
    has_kcov = any("fisher_kcov" in d for d in data.values())

    def _live(src):
        """True if any tracer has a finite value for this source.

        Guards the legend: a series that was gathered as all-NaN (the
        M-projected bundle in the Fourier frame, the MCMC series under
        --desi-kcov) must not appear in the key, or the plot advertises data it
        is not showing."""
        return any(np.isfinite(d.get(src, {}).get(q, np.nan))
                   for d in data.values() for q, _ in _FORECAST_PANELS)
    live = {k: _live(k) for k in ("fisher_ana", "mcmc_ana", "fisher_bun",
                                  "mcmc_bun", "fisher_kcov")}

    panels = list(_FORECAST_PANELS)
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3.0 * len(panels)),
                             sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (q, ylabel) in zip(axes, panels):
        corr = q in _CORRELATION_KEYS
        for xi in x:
            ax.axvline(xi, color="gray", alpha=0.25, linewidth=0.6)

        def _rel(v, t):
            """Deviation from DESI: percent for a scale, difference for rho."""
            if not relative:
                return v
            d = data[t]["recon"].get(q, np.nan)
            if not np.isfinite(d):
                return np.nan
            if corr:
                return v - d
            return 100.0 * (v / d - 1.0) if d else np.nan

        def _xy(src):
            xs, ys = [], []
            for i, t in enumerate(tracers):
                v = data[t][src][q]
                if np.isfinite(v):
                    xs.append(i); ys.append(_rel(v, t))
            return xs, ys

        def _err(src, xs):
            ek = src + "_err"
            out = []
            for i in xs:
                t = tracers[i]
                e = data[t][ek][q]
                if relative and not corr:
                    d = data[t]["recon"].get(q, np.nan)
                    # Rescale the seed rms too, or the bar is in sigma units on
                    # a percent axis.
                    e = 100.0 * e / d if np.isfinite(d) and d else np.nan
                out.append(e)
            return out

        # color = cov (analytic/bundle); shape = estimator (o Fisher, D MCMC).
        if relative:
            ax.axhline(0.0, color="black", lw=1.4, zorder=6)
            b = _REL_BAND["corr" if corr else "scale"]
            ax.axhspan(-b, b, color="gray", alpha=0.12, zorder=0)
        else:
            ax.scatter(*_xy("recon"), marker=MARKER_DESI, s=area(MS_DESI),
                       color="black", linewidths=LW_DESI, zorder=Z_DESI)
        for _src, _col in (("fisher_ana", c_ana), ("fisher_bun", c_bun)) + (
                (("fisher_kcov", c_kcov),) if has_kcov else ()):
            ax.scatter(*_xy(_src), marker=MARKER_FISHER, s=area(MS_FISHER),
                       facecolors="none", edgecolors=_col,
                       linewidth=LW_FISHER, zorder=Z_FISHER)
        for src, col in (("mcmc_ana", c_ana), ("mcmc_bun", c_bun)):
            mx, my = _xy(src)
            me = _err(src, mx)
            if any(e > 0 for e in me):
                ax.errorbar(mx, my, yerr=me, fmt="none",
                            ecolor=col,
                            elinewidth=1.3, capsize=4, capthick=1.3,
                            zorder=Z_ERRORBAR)
            ax.scatter(mx, my, marker=MARKER_MCMC, s=area(MS_MCMC), color=col,
                       linewidth=0, zorder=Z_MCMC)

        if relative:
            ax.set_ylabel(ylabel + (r"  $-$ DESI" if corr
                                    else r"  $/\,$DESI $-1$  [%]"))
        else:
            ax.set_ylabel(ylabel)
            # Anchor at zero for a SCALE only. rho is negative (~-0.44), so
            # forcing the bottom to 0 gave matplotlib an inverted range that
            # put every point outside the axis -- an empty panel, with the
            # values present in the data and silently unplottable.
            if not corr:
                ax.set_ylim(0.0, None)
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.7, axis="y")

    # The same series is a DIFFERENT object in the two frames, so the label has
    # to say which. In config it is DESI's covariance read straight out of the
    # bundle, in the space it was measured. In fourier it can only be reached
    # through M^T cov_xi^-1 M, and that transform is most of what the series
    # then shows -- 64-80% against DESI at a matched kmax.
    _bun_tag = "" if space == "config" else " (M-projected)"
    # The "analytic" series is a DIFFERENT covariance in each configuration and
    # the legend has to say which. Grieb is the CONFIG-space double-Bessel
    # xi-covariance specifically; the Fourier frame's unwindowed series is
    # desilike's FKP Gaussian (+SSC+recon-shot), and the windowed one is not
    # ours at all -- it is thecov's, built from the survey randoms.
    _ana_tag = ("analytic (Grieb) cov" if space == "config"
                else "thecov windowed cov" if windowed
                else "analytic FKP Gaussian cov")
    _mk_f = lambda col, lab: Line2D([0], [0], marker=MARKER_FISHER,
                                    linestyle="", markersize=MS_FISHER,
                                    markerfacecolor="none",
                                    markeredgecolor=col,
                                    markeredgewidth=LW_FISHER, label=lab)
    _mk_m = lambda col, lab: Line2D([0], [0], marker=MARKER_MCMC, linestyle="",
                                    markersize=MS_MCMC, markerfacecolor=col,
                                    markeredgecolor="none", label=lab)
    if relative:
        handles = [Line2D([0], [0], color="black", lw=1.4,
                          label="DESI published, DR1 bao-recon (zero line)"),
                   Line2D([0], [0], color="gray", lw=6, alpha=0.35,
                          label=r"$\pm$10% ($\pm$0.05 on $\rho$)")]
    else:
        handles = [Line2D([0], [0], marker=MARKER_DESI, linestyle="",
                          markersize=MS_DESI, markeredgewidth=LW_DESI,
                          color="black",
                          label="DESI published, DR1 bao-recon")]
    for src, mk, col, lab in (
            ("fisher_ana", _mk_f, c_ana, _ana_tag),
            ("mcmc_ana", _mk_m, c_ana, _ana_tag),
            ("fisher_bun", _mk_f, c_bun, f"DESI bundle cov{_bun_tag}"),
            ("mcmc_bun", _mk_m, c_bun, f"DESI bundle cov{_bun_tag}")):
        if live[src]:
            est = "Fisher" if src.startswith("fisher") else "MCMC"
            tail = "" if est == "Fisher" else " (error bar = seed rms)"
            handles.append(mk(col, f"{est}, {lab}{tail}"))
    if has_kcov and live["fisher_kcov"]:
        handles.append(_mk_f(c_kcov,
                             "Fisher, DESI k-space cov (PRE-recon, k<0.2)"))
    axes[0].legend(handles=handles, fontsize=7, loc="upper right")
    axes[-1].set_xticks(x); axes[-1].set_xticklabels(display, rotation=20)
    axes[0].set_title(
        f"{space.capitalize()}-space BAO forecast vs DESI DR1 published"
        + ("  [all series at kmax=0.20; MCMC dropped]" if has_kcov else "")
        + ("  --  RELATIVE, color = covariance, shape = estimator" if relative
           else "  --  color = covariance, shape = estimator"))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved plot to: {out_path}")


def run_forecast(space, relative=False, desi_kcov=False, m_projected=False,
                 windowed=False, mcmc_dir=None, cosmology="fiducial"):
    if windowed and space != "fourier":
        raise SystemExit("--windowed is fourier-only: the config path convolves "
                         "with DESI's window already (gaussxi_cov_on_bundle_grid).")
    if desi_kcov and space != "fourier":
        raise SystemExit("--desi-kcov is fourier-only: it substitutes DESI's "
                         "full-shape P(k) covariance, which has no config-space "
                         "counterpart (config already uses DESI's own xi cov).")
    data = (_gather_config(mcmc_dir=mcmc_dir, cosmology=cosmology)
            if space == "config"
            else _gather_fourier(desi_kcov=desi_kcov, m_projected=m_projected,
                                 windowed=windowed, mcmc_dir=mcmc_dir,
                                 cosmology=cosmology))
    _print_table(data, space)
    # `windowed` MUST be in the stem. Without it the windowed and unwindowed
    # Fourier plots share a filename and the second run silently overwrites the
    # first -- the same clobber class as the kernel files that did not encode
    # kmax, and the two concurrent sweeps that shared a json name.
    stem = (f"bao_forecast_comparison_{space}_dr1"
            + ("_windowed" if windowed else "")
            + ("" if cosmology == "fiducial" else f"_{cosmology}")
            + ("_relative" if relative else "")
            + ("_desikcov" if desi_kcov else "")
            + ("_mproj" if m_projected else ""))
    _plot_forecast(data, plots_dir() / f"{stem}.png", space,
                   relative=relative, windowed=windowed)


# ===========================================================================
# score — Jeffreys divergence against DESI's published target covariance
# ===========================================================================
_SCORE_SERIES = [("fisher_ana", "Fisher · analytic cov"),
                 ("mcmc_ana", "MCMC · analytic cov"),
                 ("fisher_bun", "Fisher · bundle cov"),
                 ("mcmc_bun", "MCMC · bundle cov"),
                 ("fisher_kcov", "Fisher · DESI k-space cov")]


def _bao_target_cov(src):
    """The bin's TARGET covariance, as the emulator consumer draws from it.

    Anisotropic bins are a 2x2 in (D_H/r_d, D_M/r_d) with rho; isotropic bins a
    1x1 in D_V/r_d. That asymmetry is DESI's, not ours -- a qiso fit constrains
    one dilation, so there is no second axis and no correlation to carry.
    Returns None if the source does not have the bin's quantities.
    """
    dh, dm = src.get("DH_over_rs", np.nan), src.get("DM_over_rs", np.nan)
    dv, rho = src.get("DV_over_rs", np.nan), src.get("rho_DH_DM", np.nan)
    if np.isfinite(dh) and np.isfinite(dm) and np.isfinite(rho):
        return np.array([[dh * dh, rho * dh * dm], [rho * dh * dm, dm * dm]])
    if np.isfinite(dv):
        return np.array([[dv * dv]])
    return None


def _jeffreys(A, B):
    """KL(A||B) + KL(B||A) for zero-mean Gaussians: 0.5[tr(B^-1 A)+tr(A^-1 B)-2k].

    0 is identical, and it grows quadratically in the mismatch, so it ranks
    methods rather than reading as a percentage. It is the only summary that
    sees SCALE and ORIENTATION together -- an emulator consumer draws from the
    full matrix, not from sigmas and a rho separately (shapefit S130/S124).
    """
    if A is None or B is None or A.shape != B.shape:
        return float("nan")
    try:
        return jeffreys(A, B)
    except np.linalg.LinAlgError:
        return float("nan")


def _dj_equiv_sigma(dj, k):
    """D_J -> the uniform sigma error that alone would produce it.

    Inverts D_J = 0.5 k (c^2 + 1/c^2 - 2). A reference point only: it maps a
    scalar to a scalar, so it cannot say how much of a D_J is scale and how much
    is orientation."""
    if not np.isfinite(dj) or dj <= 0:
        return 0.0
    u = 1.0 + dj / k + np.sqrt((1.0 + dj / k) ** 2 - 1.0)
    return float(np.sqrt(u) - 1.0)


def _plot_score(rows, per_tracer, out_path, space, cosmology="fiducial"):
    """D_J split into the two questions it answers, following shapefit's
    `plot_score` layout.

    LEFT: the covariance CHOICE, with BOTH estimators shown per series rather
    than ranked as one flat list -- the point is the Fisher/MCMC pair within a
    covariance, which a ranked list hides by interleaving them.

    RIGHT: the estimator effect per tracer, drawn as Fisher (open circle) ->
    MCMC (filled diamond) joined by a line. The LENGTH of that connector is the
    estimator effect, which is the quantity of interest; bars would show two
    values and leave the reader to difference them by eye. Kept separate from
    the left panel because a mean over bins hides one tracer carrying a series.
    """
    if not rows:
        print("  (nothing to plot)")
        return
    # rows: (label, dj_mean, nbins) with label "<Estimator> . <cov>"
    groups, order = {}, []
    for lab, v, n in rows:
        est, cov = lab.split(" \u00b7 ", 1)
        if cov not in groups:
            groups[cov] = {}; order.append(cov)
        groups[cov][est] = (v, n, lab)
    C = {"analytic cov": "tab:blue", "bundle cov": "tab:orange",
         "DESI k-space cov": "tab:green",
         # frames mode: the group is the FRAME, not the covariance
         "config-space, Grieb cov": "tab:blue",
         "fourier-space, windowed cov": "tab:purple"}
    frames = space == "frames"
    # Every series scoring the same number of bins means the count carries no
    # information; it is shown per bar only when they differ or fall short.
    _counts = {n for g in groups.values() for _, n, _ in g.values()}
    full_coverage = _counts == {len(_TRACERS)}
    # Rank the covariance groups by the best estimator each can offer (MCMC
    # where chains exist), as shapefit's plot_score does, so the best series
    # sits at the top of the inverted axis. Ranking is between GROUPS only --
    # a series' Fisher and MCMC bars stay paired, which is the comparison the
    # panel is for.
    order.sort(key=lambda cov: (groups[cov].get("MCMC")
                                or groups[cov]["Fisher"])[0])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.5, 5.2),
                                   gridspec_kw={"width_ratios": [1.15, 1.0]})

    y = np.arange(len(order), dtype=float)
    h = 0.38
    for i, cov in enumerate(order):
        col = C.get(cov, "gray")
        for k, est in enumerate(e for e in ("Fisher", "MCMC") if e in groups[cov]):
            v, n, _ = groups[cov][est]
            yy = i + (k - 0.5) * h
            axL.barh(yy, v, height=h, color=col,
                     alpha=0.35 if est == "Fisher" else 0.9,
                     edgecolor=col, lw=1.2)
            # The bin count appears ONLY when some series is short. It is not
            # decoration -- a series scoring fewer bins is not comparable to
            # one scoring all six, and without it a D_J of 0.009 over 2 bins
            # reads as though it beat one of 0.057 over 6 (which is how the
            # ell-less MCMC rows, scoring only the two isotropic bins, used to
            # look like the best series on the plot). But when every series is
            # complete it is the same number on every bar, so it is dropped.
            axL.text(v + 0.002, yy,
                     f"{v:.3f}  {est}" + ("" if full_coverage else f"  ({n})"),
                     va="center", fontsize=8)
    axL.set_yticks(y)
    axL.set_yticklabels(order, fontsize=9)
    axL.invert_yaxis()
    axL.set_xlim(0, max(v for _, v, _ in rows) * 1.55)
    axL.set_xlabel(r"$D_J$ vs DESI DR1   (0 = identical, lower is better)")
    axL.set_title("Frame + covariance choice, Fisher only" if frames
                  else "Covariance choice, both estimators", fontsize=10)
    axL.grid(axis="x", alpha=0.3)

    tr = [t for t in _TRACERS
          if any(t in per_tracer.get(l, {}) for l, _, _ in rows)]
    x = np.arange(len(tr))
    # No x-dodge: every series sits on its tracer's own x, so points are
    # directly comparable by eye and the Fisher->MCMC connector is vertical.
    for cov in order:
        col = C.get(cov, "gray")
        fl = groups[cov].get("Fisher", (None, None, None))[2]
        ml = groups[cov].get("MCMC", (None, None, None))[2]
        fv = [per_tracer.get(fl, {}).get(t, np.nan) for t in tr]
        mv = [per_tracer.get(ml, {}).get(t, np.nan) for t in tr]
        for xi, a, b in zip(x, fv, mv):
            if np.isfinite(a) and np.isfinite(b):
                axR.annotate("", xy=(xi, b), xytext=(xi, a),
                             arrowprops=dict(arrowstyle="->", color=col, lw=1.3,
                                             alpha=0.8))
        if np.any(np.isfinite(fv)):
            axR.plot(x, fv, MARKER_FISHER, mfc="none", color=col,
                     ms=MS_FISHER, linestyle="none",
                     label=f"{cov} - Fisher")
        if np.any(np.isfinite(mv)):
            axR.plot(x, mv, MARKER_MCMC, color=col, ms=MS_MCMC,
                     linestyle="none", label=f"{cov} - MCMC")
    axR.set_xticks(x)
    axR.set_xticklabels([_DISPLAY.get(t, t) for t in tr], rotation=30, ha="right")
    axR.set_ylabel(r"$D_J$ vs DESI DR1")
    axR.set_title("Per tracer" if frames
                  else "Estimator effect, per tracer", fontsize=10)
    axR.legend(fontsize=7.5, loc="best")
    axR.grid(alpha=0.3)

    # The cosmology this was EVALUATED at, not the pipeline fiducial. These
    # are not the same thing once --cosmology is passed, and the title said
    # "at the pipeline fiducial" for a dr1_map run whose own filename carried
    # dr1_map -- a figure that contradicted its own name.
    _p = {**core.PARAM_DEFAULTS, **core.resolve_cosmology(cosmology)}
    _cos = (r"$\Omega_m$=%.4f, $h\,r_{\rm drag}$=%.2f Mpc"
            % (float(_p["Om"]), float(_p["hrdrag"])))
    _at = ("the pipeline fiducial" if cosmology == "fiducial"
           else f"DESI's {cosmology}")
    _what = ("config vs windowed-fourier frame, Fisher only" if frames
             else f"{space}-space target covariance")
    fig.suptitle(f"BAO {_what} vs DESI DR1 - Jeffreys divergence" + "\n"
                 + f"at {_at} (" + _cos + ")", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"\nSaved plot to: {out_path}")


def run_score(space, desi_kcov=False, m_projected=False, windowed=False,
              mcmc_dir=None, cosmology="fiducial"):
    """Score each series' target covariance against DESI's, via D_J.

    `space="frames"` scores the two FRAMES against each other instead of the
    series within one frame: config-space Fisher on the Grieb cov, against
    Fourier-space Fisher on thecov's windowed cov. Both are the same estimator
    at the same fiducial, so the only thing that differs is the frame and the
    covariance that comes with it -- which is the comparison the per-frame
    plots cannot make, since each scores against DESI in isolation.

    Fisher only, deliberately. The Fourier MCMC counterpart does not exist for
    every tracer yet, and pairing a complete Fisher series against a partial
    MCMC one is how a frame wins on coverage rather than on agreement.
    """
    if space == "frames":
        cfg = _gather_config(mcmc_dir=mcmc_dir, cosmology=cosmology)
        fou = _gather_fourier(windowed=True, mcmc_dir=mcmc_dir,
                              cosmology=cosmology)
        series = [(cfg, "fisher_ana", "Fisher \u00b7 config-space, Grieb cov"),
                  (fou, "fisher_ana", "Fisher \u00b7 fourier-space, windowed cov")]
        data = cfg                      # DESI reference is the same in both
    else:
        data = (_gather_config(mcmc_dir=mcmc_dir, cosmology=cosmology)
                if space == "config"
                else _gather_fourier(desi_kcov=desi_kcov, m_projected=m_projected,
                                     windowed=windowed, mcmc_dir=mcmc_dir,
                                     cosmology=cosmology))
        series = [(data, k, lab) for k, lab in _SCORE_SERIES]
    _hdr = ("frames: config vs windowed fourier" if space == "frames"
            else f"{space}-space")
    print(f"\n=== DR1 {_hdr}: agreement with DESI's target covariance ===")
    print("  sigma  mean |sigma/DESI - 1| over the bin's quantities (scale only)")
    print("  rho    mean |rho - rho_DESI|, anisotropic bins only (orientation only)")
    print("  D_J    Jeffreys divergence on the FULL target covariance "
          "(2x2 aniso, 1x1 iso)")
    print("         -- the only column that sees scale and orientation together.\n")
    hdr = (f"  {'series':38s} {'bins':>5s} {'sigma':>8s} {'rho':>8s} {'D_J':>9s} "
           f"{'~unif sigma err':>16s}   per-tracer D_J")
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    plot_rows, plot_per = [], {}
    for data, key, label in series:
        rows, sig_err, rho_err, per = [], [], [], []
        for t in _TRACERS:
            src = data[t].get(key)
            if src is None:
                continue
            B = _bao_target_cov(data[t]["recon"])
            A = _bao_target_cov(src)
            dj = _jeffreys(A, B)
            if not np.isfinite(dj):
                continue
            rows.append(dj); per.append(f"{t}:{dj:.3f}")
            plot_per.setdefault(label, {})[t] = dj
            for q in ("DH_over_rs", "DM_over_rs", "DV_over_rs"):
                a, b = src.get(q, np.nan), data[t]["recon"].get(q, np.nan)
                if np.isfinite(a) and np.isfinite(b) and b:
                    sig_err.append(abs(a / b - 1.0))
            ra, rb = src.get("rho_DH_DM", np.nan), data[t]["recon"].get("rho_DH_DM", np.nan)
            if np.isfinite(ra) and np.isfinite(rb):
                rho_err.append(abs(ra - rb))
        if not rows:
            continue
        dj_mean = float(np.mean(rows))
        # k=2 for the aniso bins, which dominate the average.
        # The bin count is load-bearing, not decoration: a series that scores
        # fewer bins is not comparable to one that scores all six, and without
        # this column a D_J of 0.009 over 2 bins reads as though it beat one of
        # 0.057 over 6. It used to be the MCMC rows that dropped out, because
        # the sweeps carried no rho and an anisotropic bin then has no 2x2 to
        # compare; `_MCMC_KEY` now maps it, so they score the full six.
        print(f"  {label:38s} {len(rows):5d} {np.mean(sig_err):8.3f} "
              f"{(np.mean(rho_err) if rho_err else float('nan')):8.3f} "
              f"{dj_mean:9.3f} {_dj_equiv_sigma(dj_mean, 2):15.1%}   "
              + "  ".join(per))
        plot_rows.append((label, dj_mean, len(rows)))
        if len(rows) < len(_TRACERS):
            print(f"  {'':38s} {'':5s} ^ {len(_TRACERS) - len(rows)} bin(s) absent: "
                  f"no rho in this source, so anisotropic bins have no 2x2 "
                  f"-- NOT comparable to a full-coverage row")
    print()
    # Same clobber hazard as run_forecast's stem: without the flags in the name
    # a windowed score run overwrites the unwindowed one.
    stem = (f"bao_score_comparison_{space}_dr1"
            + ("_windowed" if windowed else "")
            + ("" if cosmology == "fiducial" else f"_{cosmology}")
            + ("_desikcov" if desi_kcov else "")
            + ("_mproj" if m_projected else ""))
    _plot_score(plot_rows, plot_per, plots_dir() / f"{stem}.png", space,
                cosmology=cosmology)


# ===========================================================================
# cov — analytic Grieb Gaussian vs DESI bundle (RascalC) covariance
# ===========================================================================
def _corr(C):
    d = np.sqrt(np.clip(np.diag(C), 1e-300, None))
    return C / np.outer(d, d)


def _covs(tracer):
    """(Cg, Cb): Grieb Gaussian and DESI bundle cov on the bundle observable grid."""
    cfg = get_tracer_config(tracer, data_release="dr1")
    apmode = "qiso" if _is_sparse(tracer) else "qparqper"
    theta, hrdrag = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **cc._FID})
    info = core.build_bao_likelihood(
        N_tracers=cc._get_ntracers(tracer), theta_cosmo=theta, hrdrag=hrdrag,
        tracer_bin=tracer, zrange=cfg["zrange"], z_eff=float(cfg["z_eff"]),
        area=tracer_area(tracer, "dr1"), apmode=apmode, lean=True)
    bundle = cc.load_bundle(tracer)
    Cb = 0.5 * (np.asarray(bundle["cov"]) + np.asarray(bundle["cov"]).T)
    _, Cg = cc.gaussxi_cov_on_bundle_grid(tracer, info, bundle)  # windowed, matches Cb grid
    Cg = 0.5 * (Cg + Cg.T)
    return Cg, Cb


def _plot_cov(covs, matrix, out_path):
    tracers = list(covs.keys())
    ncol = len(tracers)
    fig, axes = plt.subplots(3, ncol, figsize=(2.6 * ncol, 8.2),
                             squeeze=False, constrained_layout=True)
    row_labels = ["Grieb Gaussian", "DESI bundle (RascalC)", "Gaussian − bundle"]

    im = None
    for j, t in enumerate(tracers):
        Cg, Cb = covs[t]
        if matrix == "corr":
            A, B = _corr(Cg), _corr(Cb)
            scale = None
        else:  # cov: per-tracer normalization so the column is self-comparable
            scale = max(float(np.max(np.abs(Cg))), float(np.max(np.abs(Cb))), 1e-300)
            A, B = Cg / scale, Cb / scale
        for i, M in enumerate([A, B, A - B]):
            ax = axes[i, j]
            im = ax.imshow(M, cmap="seismic", vmin=-1, vmax=1, origin="upper")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(t if scale is None else f"{t}\nscale={scale:.1e}", fontsize=10)
            if j == 0:
                ax.set_ylabel(row_labels[i], fontsize=10)

    label = "correlation" if matrix == "corr" else "C / max|C| (per tracer)"
    fig.colorbar(im, ax=axes, shrink=0.5, label=label)
    fig.suptitle(
        f"BAO ξ-covariance: analytic Grieb Gaussian vs DESI bundle RascalC "
        f"(DR1, {matrix})", fontsize=13)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"wrote {out_path}")


def run_cov(matrix, tracers):
    covs = {}
    for t in tracers:
        print(f"building covs for {t} ...", flush=True)
        covs[t] = _covs(t)
    for m in (["corr", "cov"] if matrix == "both" else [matrix]):
        _plot_cov(covs, m, plots_dir() / f"bao_cov_comparison_{m}_dr1.png")


# ===========================================================================
# theory — pipeline native ξ-theory vs DESI bundle data
#
# The pipeline includes broadband (BB) as Schur-MARGINALIZED nuisance params,
# not fixed values. The dashed (BB=0) curve is the raw theory shape; the gap to
# the data is the broadband the pipeline marginalizes away. The solid curve adds
# the maximum-likelihood BB (the visual stand-in for marginalization). The
# reported χ²/dof is AFTER marginalizing BB — only the BAO/shape residual.
# ===========================================================================
def _predict_tracer(tracer):
    """(bundle, pred, b1): pipeline native ξ theory (BB=0) windowed to the bundle grid."""
    apmode = "qiso" if _is_sparse(tracer) else "qparqper"
    info, native, bundle = cc.build_native_theory_mcmc(tracer, apmode)
    pred = cc._predict(native, bundle, info["params"])
    return bundle, pred, float(info["params"]["b1"])


def _best_fit_bb(data, pred, C_inv, BB):
    A = BB.T @ C_inv @ BB
    b = BB.T @ C_inv @ (data - pred)
    return BB @ np.linalg.solve(A, b)


def _chi2_marg(data, pred, C_inv, BB):
    A = BB.T @ C_inv @ BB
    b = BB.T @ C_inv @ (data - pred)
    chi2_full = float((data - pred) @ C_inv @ (data - pred))
    return chi2_full - float(b @ np.linalg.solve(A, b))


def run_theory(tracers):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    colors = {"0": "C0", "2": "C3", "4": "C2"}

    for i, tracer in enumerate(tracers):
        ax = axes[i]
        try:
            bundle, pred, b1 = _predict_tracer(tracer)
        except Exception as e:  # keep the grid intact if one tracer fails
            ax.text(0.5, 0.5, f"{tracer}\nFAILED: {e}", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_title(tracer)
            continue

        data = np.concatenate(bundle["obs_data"])
        cov = 0.5 * (bundle["cov"] + bundle["cov"].T)
        err = np.sqrt(np.diag(cov))
        C_inv = np.linalg.inv(cov)
        BB = cc.bb_basis(bundle["obs_ells"], bundle["obs_s"], data.size, powers=_BB_POWERS)
        chi2_m = _chi2_marg(data, pred, C_inv, BB)
        dof = data.size - BB.shape[1]
        pred_bb = pred + _best_fit_bb(data, pred, C_inv, BB)

        idx = 0
        for j, ell in enumerate(bundle["obs_ells"]):
            s = np.asarray(bundle["obs_s"][j]); s2 = s ** 2
            n = len(s); c = colors[str(ell)]; sl = slice(idx, idx + n)
            ax.errorbar(s, s2 * data[sl], yerr=s2 * err[sl], fmt="o", ms=3, capsize=2,
                        color=c, alpha=0.8, zorder=3, label=f"data ℓ={ell}")
            ax.plot(s, s2 * pred[sl], "--", color=c, lw=1.5, alpha=0.7,
                    label=f"theory ℓ={ell}")
            ax.plot(s, s2 * pred_bb[sl], "-", color=c, lw=2, alpha=0.9,
                    label=f"theory+BB ℓ={ell}")
            idx += n

        ax.set_xlabel(r"$s$ [$h^{-1}$ Mpc]")
        ax.set_ylabel(r"$s^2 \xi(s)$ [$h^{-2}$ Mpc$^2$]")
        ax.set_title(f"{tracer}   b1 = {b1:.2f}\n"
                     f"χ²(BB-marg)/dof = {chi2_m:.1f}/{dof} = {chi2_m / dof:.2f}")
        ax.legend(fontsize=7, loc="best")
        ax.grid(alpha=0.3)
        ax.axhline(0, color="k", lw=0.5, alpha=0.3)

    fig.suptitle("Pipeline native ξ-theory vs DESI DR1 bundle data\n"
                 "(dashed = theory, BB=0; solid = theory + best-fit DESI broadband)",
                 fontsize=12)
    fig.tight_layout()
    out = plots_dir() / "bao_theory_comparison_dr1.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


_WINDOWED_HELP = (
    "fourier only: convolve the analytic series with DESI's survey window -- "
    "thecov kernels for the covariance, pypower wmatrix for the derivatives, "
    "which core.py requires as a pair. OFF by default, and it raises rather "
    "than falls back when a tracer has no cached kernel, so an unwindowed "
    "forecast can never be mistaken for a windowed one. Only tracers with a "
    "built kernel can be plotted.")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command")

    pf = sub.add_parser("forecast", help="Fisher + MCMC σ vs DESI bao-recon (default)")
    pf.add_argument("--space", choices=["config", "fourier"], default="config",
                    help="Covariance frame for the four model series.")
    pf.add_argument("--m-projected", action="store_true",
                    help="fourier only: restore the `bundle` series, DESI's xi "
                         "covariance pushed into k as M^T cov^-1 M. Off by "
                         "default because DESI measured BAO in CONFIGURATION "
                         "space -- there is no post-recon P(k) bundle -- and the "
                         "projection overshoots DESI by 64-80%% on every sigma at "
                         "a matched kmax, against <=25%% for either real "
                         "covariance. The config frame needs no such flag: its "
                         "bundle series reads bundle[\'cov\'] directly.")
    pf.add_argument("--desi-kcov", action="store_true",
                    help="fourier only: add a third series using DESI's own "
                         "full-shape P(k) covariance instead of the xi cov "
                         "projected through M^T cov^-1 M. The projection is "
                         "lossy (README.md:230) and measurably so -- it pins "
                         "rho at -0.34 for every tracer and overshoots DESI by "
                         "55-90%%. The substitute is PRE-RECONSTRUCTION and only "
                         "reaches k=0.1975, so this series is a diagnostic of "
                         "the projection, not a forecast. No combined LRG+ELG "
                         "bundle exists, so LRG3+ELG1 is absent from it.")
    pf.add_argument("--windowed", action="store_true", help=_WINDOWED_HELP)
    pf.add_argument("--cosmology", default="fiducial",
                    choices=["fiducial", "dr1_map"],
                    help="evaluate BOTH the Fisher and the MCMC at this cosmology. dr1_map is DESI's published BAO-alone MAP. They move TOGETHER by design -- a Fisher at one cosmology beside chains at another is the mismatch S102 is about. Needs a sweep stamped with the same cosmology (S103b); the plot filename carries it.")
    pf.add_argument("--mcmc-dir", default=None,
                    help="directory of an mcmc sweep to plot (its MERGED json, or the per-job jsons). Default: the newest sweep under logs_dir('bao') whose windowed flag matches, then the legacy in-repo cache.")
    pf.add_argument("--relative", action="store_true",
                    help="plot the deviation FROM DESI instead of the value: "
                         "sigma as a percentage, rho as a difference. Same "
                         "numbers; the absolute view cannot be read as an error "
                         "because each panel's marker gap is in its own units.")

    ps = sub.add_parser("score", help="Jeffreys divergence vs DESI's target covariance")
    ps.add_argument("--space", choices=["config", "fourier", "frames"],
                    default="config",
                    help="'frames' scores config-space Fisher (Grieb cov) "
                         "against fourier-space Fisher (windowed cov) instead "
                         "of the series within one frame")
    ps.add_argument("--desi-kcov", action="store_true",
                    help="fourier only: include DESI's k-space covariance series "
                         "(pre-recon, forces kmax=0.20 on every series)")
    ps.add_argument("--m-projected", action="store_true",
                    help="fourier only: include the M-projected bundle series")
    ps.add_argument("--windowed", action="store_true", help=_WINDOWED_HELP)
    ps.add_argument("--cosmology", default="fiducial",
                    choices=["fiducial", "dr1_map"],
                    help="evaluate BOTH the Fisher and the MCMC at this cosmology. dr1_map is DESI's published BAO-alone MAP. They move TOGETHER by design -- a Fisher at one cosmology beside chains at another is the mismatch S102 is about. Needs a sweep stamped with the same cosmology (S103b); the plot filename carries it.")
    ps.add_argument("--mcmc-dir", default=None,
                    help="directory of an mcmc sweep to plot (its MERGED json, or the per-job jsons). Default: the newest sweep under logs_dir('bao') whose windowed flag matches, then the legacy in-repo cache.")

    pc = sub.add_parser("cov", help="Grieb Gaussian vs bundle RascalC covariance")
    pc.add_argument("--tracers", nargs="+", default=_TRACERS, choices=_TRACERS)
    pc.add_argument("--matrix", choices=["corr", "cov", "both"], default="corr",
                    help="correlation, per-tracer-normalized covariance, or both")

    pt = sub.add_parser("theory", help="pipeline native ξ-theory vs bundle data")
    pt.add_argument("--tracers", nargs="+", default=_TRACERS, choices=_TRACERS)

    args = ap.parse_args()
    cmd = args.command or "forecast"
    if cmd == "score":
        run_score(getattr(args, "space", "config"),
                  desi_kcov=getattr(args, "desi_kcov", False),
                  m_projected=getattr(args, "m_projected", False),
                  windowed=getattr(args, "windowed", False),
                  mcmc_dir=getattr(args, "mcmc_dir", None),
                  cosmology=getattr(args, "cosmology", "fiducial"))
    elif cmd == "forecast":
        run_forecast(getattr(args, "space", "config"),
                     relative=getattr(args, "relative", False),
                     desi_kcov=getattr(args, "desi_kcov", False),
                     m_projected=getattr(args, "m_projected", False),
                     windowed=getattr(args, "windowed", False),
                     mcmc_dir=getattr(args, "mcmc_dir", None),
                  cosmology=getattr(args, "cosmology", "fiducial"))
    elif cmd == "cov":
        run_cov(args.matrix, args.tracers)
    elif cmd == "theory":
        run_theory(args.tracers)


if __name__ == "__main__":
    main()
