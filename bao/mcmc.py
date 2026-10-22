"""BAO MCMC — one CLI for both the config-space (ξ) and Fourier-space (P)
forecasts. Pick the frame with ``--space {config,fourier}``.

  config  : native ξ-theory + Grieb/bundle covariance, sampled with raw emcee on
            the log-prob from config_space.make_log_prob.  --cov gaussxi|bundle|both.
  fourier : the desilike P-likelihood from core.build_bao_likelihood, sampled with
            raw emcee (see `_sweep_fourier`); bundle cov is substituted as the precision via
            precision = Mᵀ cov_ξ⁻¹ M, M = W·H_Hankel.  --cov analytic|bundle|both.

Both frames reduce each chain to σ(DH/rd), σ(DM/rd), σ(DV/rd) and write the same
combined seed-sweep file:

  mcmc_{space}.json   {tracer: {cov: {seed: {DH,DM,DV}}}}   — the full --seeds
          sweep, merge-updated per (tracer, cov) so partial --tracers/--cov runs
          accumulate safely. Consumed by comparison_plots.py forecast for both the
          scatter points (mean over seeds) and the σ-of-σ error bars.

Sparse tracers (BGS, QSO) use the isotropic qiso fit — DH/DM are degenerate and
reported NaN; DV is the constrained quantity. Reference σ is DESI bao-recon
stat-only (desi_reference.py), NOT desi_data.csv.

Usage (from bao/, emulator env):
    LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \
        ~/miniconda3/envs/emulator/bin/python mcmc.py --space config
    # fourier, bundle cov, seed sweep (mean ± σ-of-σ error bars in the plot):
    ... mcmc.py --space fourier --cov bundle --seeds 42 43 44 45 46
    # one tracer (merge-updates just LRG1 in the combined file):
    ... mcmc.py --space config --tracers LRG1 --seeds 42 43
"""
from __future__ import annotations

import argparse
import functools
import datetime as _dt
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLBACKEND", "Agg")

print = functools.partial(print, flush=True)

import h5py
import numpy as np
import pandas as pd
from scipy.special import spherical_jn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from tracer_forecast_emulator.bao import core
from tracer_forecast_emulator.bao.desi_reference import _recon_sigmas
from util import (TRACER_CONFIGS, get_tracer_config, tracer_area, chains_dir,
                  effective_redshift)

_HERE = Path(__file__).resolve().parent
_TRACERS = ["BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO"]
_ISO = ("BGS", "QSO")

# config-space sampler default
# DESI's configuration-space broadband, matching the Fisher labels (bao/§125).
# "desi_adame24" reproduces chains run before it (polynomial terms only).
_BB_BASIS = "desi_pcs2"

# fourier-space constants
_FID = core.FID_COSMOLOGY   # ONE definition (core); guarded below
core.assert_desi_fiducial()  # DESI's alphas are relative to THEIR fiducial
# Nominal footprints, kept for --data-release validation ONLY. They are NOT
# the per-tracer areas: priority and imaging vetoes remove different sky per
# sample (DESI 2024 II Table 2). `_sweep_fourier` passed the uniform dr1 value
# to every tracer until 2026-08-25 -- the same seam `e77905b` left in
# config_space, closed there but missed here, so the Fourier chains carry it.
# Valid --data-release values. NOT an area source: this was a {release: area}
# dict whose values nothing ever read, while shapefit/core.py cited it as the
# authority for footprints. Areas resolve PER TRACER through
# `util.tracer_area` (DESI 2024 II Table 2); a uniform 14000 for dr2 would be
# the same class of error e77905b made on the Fourier path.
_DATA_RELEASES = ("dr1", "dr2")
_DR1_DIR = Path.home() / "data" / "desi" / "bao_dr1"
_LIK_DIR = _DR1_DIR / "likelihoods"
_NAME_MAP = {"LRG3_ELG1": "LRG3+ELG1", "Lya_QSO": "Lya QSO"}
def _chain_base(save_chain, stem):
    """Where this seed's chain and its checkpoint go.

    Matches shapefit: `--save-chain <path>` lets the CALLER choose, and
    `run_mcmc_sweep.sh` points it at that sweep's own RUNDIR so chains, the
    checkpoints derived from them, and the result json all live together and
    two concurrent sweeps cannot collide. BAO previously hardcoded a boolean
    flag to `bao/chains_fourier/` inside the working tree -- which put hundreds
    of MB in a public repo AND, having no timestamp in the filename, let a
    second sweep of the same configuration silently overwrite the first.

    A bare `--save-chain` (no path), or the config frame which takes none,
    falls back to `util.chains_dir("bao")` in the scratch tree.
    """
    if isinstance(save_chain, Path):
        p = Path(save_chain)
        # A directory, or a path the caller wants per-seed names under.
        if p.suffix != ".npz":
            return p / f"{stem}.npz"
        return p.with_name(f"{p.stem}_{stem}{p.suffix}")
    return chains_dir("bao") / f"{stem}.npz"
_BUNDLES = {
    "BGS":       "likelihood_correlation-recon-poles_BGS_BRIGHT-21.5_GCcomb_z0.1-0.4.h5",
    "LRG1":      "likelihood_correlation-recon-poles_LRG_GCcomb_z0.4-0.6.h5",
    "LRG2":      "likelihood_correlation-recon-poles_LRG_GCcomb_z0.6-0.8.h5",
    "LRG3_ELG1": "likelihood_correlation-recon-poles_LRG+ELG_LOPnotqso_GCcomb_z0.8-1.1.h5",
    "ELG2":      "likelihood_correlation-recon-poles_ELG_LOPnotqso_GCcomb_z1.1-1.6.h5",
    "QSO":       "likelihood_correlation-recon-poles_QSO_GCcomb_z0.8-2.1.h5",
}

# cov labels valid per space; "both" expands to the two real labels.
_COVS = {"config": ["gaussxi", "bundle"], "fourier": ["analytic", "bundle"]}


# ===========================================================================
# shared
# ===========================================================================
def _reduce_sigmas(samples, apmode, DH, DM, DV):
    """σ(DH/rd), σ(DM/rd), σ(DV/rd) and ρ(DH,DM) from per-parameter sample
    arrays. `samples` maps param name → 1-D chain (post burn-in). qiso reports
    DH/DM/rho as NaN: a one-parameter fit has no second axis to correlate with.

    rho is recorded because the sigmas alone do not describe the posterior --
    `comparison_plots.py score` compares the FULL 2x2 target covariance against
    DESI's, and a source without rho has no 2x2, so its anisotropic bins drop
    out of the ranking entirely. The matrix was already being built here for the
    D_V combination; only its off-diagonal was being discarded.

    rho(DH, DM) == rho(qpar, qper): DH = qpar*DH_fid and DM = qper*DM_fid are
    POSITIVE rescalings, so the correlation is identical in either basis -- the
    same argument `desi_reference._recon_rho` makes for DESI's side."""
    if apmode == "qiso":
        sq = float(np.asarray(samples["qiso"]).std(ddof=1))
        return {"DH": float("nan"), "DM": float("nan"), "DV": sq * DV,
                "rho": float("nan")}
    qp = np.asarray(samples["qpar"])
    qq = np.asarray(samples["qper"])
    cov = np.cov(qp, qq, ddof=1)
    g = np.array([1.0 / 3.0, 2.0 / 3.0])
    _den = np.sqrt(max(cov[0, 0], 0.0) * max(cov[1, 1], 0.0))
    return {"DH": float(qp.std(ddof=1) * DH), "DM": float(qq.std(ddof=1) * DM),
            "DV": float(np.sqrt(max(g @ cov @ g, 0.0)) * DV),
            "rho": float(cov[0, 1] / _den) if _den > 0 else float("nan")}


def _recon_ref(tracer, DH, DM, DV):
    """DESI bao-recon stat-only reference σ; print and return (rDH, rDM, rDV)."""
    ref = _recon_sigmas(tracer, {"DH_over_rd_fid": DH, "DM_over_rd_fid": DM,
                                 "DV_over_rd_fid": DV})
    rDH, rDM, rDV = (ref.get("DH_over_rs", np.nan), ref.get("DM_over_rs", np.nan),
                     ref.get("DV_over_rs", np.nan))
    print(f"  recon σ: DH={rDH:.4f}  DM={rDM:.4f}  DV={rDV:.4f}")
    return rDH, rDM, rDV


def _print_seed(tracer, cov, seed, sig, ref):
    rDH, rDM, rDV = ref
    print(f"  [{tracer} {cov} seed={seed}] "
          f"DH={sig['DH']:.4f} (M/D={sig['DH']/rDH:.3f})  "
          f"DM={sig['DM']:.4f} (M/D={sig['DM']/rDM:.3f})  "
          f"DV={sig['DV']:.4f} (M/D={sig['DV']/rDV:.3f})")


# ===========================================================================
# config-space sweep
# ===========================================================================
def _sweep_config(tracer, covs, seeds, nwalkers, niter, burn,
                  data_release="dr1", cosmology=None):
    """{cov: {seed: {DH,DM,DV}}} for the config-space (native-ξ) frame.

    `cosmology` moves the THEORY only. Unlike fourier there is no SYNTHETIC
    data vector to move: this path fits DESI's REAL measured xi
    (`bundle["obs_data"]`), so the data is fixed and the cosmology sets the
    template the alphas are measured against. That is the D@MAP + C@fiducial
    configuration by construction here.
    """
    from tracer_forecast_emulator.bao import config_space as M

    apmode = "qiso" if tracer in _ISO else "qparqper"
    info, native, bundle = M.build_native_theory_mcmc(tracer, apmode,
                                                      cosmology=cosmology)
    Cb = np.asarray(bundle["cov"]).copy()
    _, Cg = M.gaussxi_cov_on_bundle_grid(tracer, info, bundle,
                                         cosmology=cosmology)
    cov_map = {"gaussxi": Cg, "bundle": Cb}

    tmpl = info["template"]
    # The template's own z_eff -- derived at DR1's N since bao/§124 -- so DV's
    # AP combination is evaluated at the redshift the chain's distances are.
    z = float(info["z_eff"])
    # S103: hrdrag must set r_d. DV from the AP combination, as before.
    DH, DM, _ = core.fid_over_rd(tmpl, info["rd"] * core._H_FID)
    DV = (z * DM * DM * DH) ** (1.0 / 3.0)
    print(f"\n{'=' * 70}\n  {tracer}  (config, apmode={apmode})\n{'=' * 70}")
    ref = _recon_ref(tracer, DH, DM, DV)

    out = {}
    for label in covs:
        bundle["cov"] = cov_map[label]
        log_prob, names, fid = M.make_log_prob(info, native, bundle, apmode, tracer,
                                               bb_basis=_BB_BASIS)
        out[label] = {}
        for seed in seeds:
            _base = _chain_base(None, f"{tracer}_config_{label}_seed{seed}")
            _ck = _base.with_name(f"{_base.stem}_partial{_base.suffix}")
            _ck.parent.mkdir(parents=True, exist_ok=True)
            flat = _run_emcee(log_prob, names, fid, seed, nwalkers, niter, burn,
                              checkpoint=_ck, tag=f"{tracer}/{label} ")
            samples = {p: flat[:, i] for i, p in enumerate(names)}
            sig = _reduce_sigmas(samples, apmode, DH, DM, DV)
            out[label][str(seed)] = sig
            _print_seed(tracer, label, seed, sig, ref)
    return out


def _run_emcee(log_prob, names, fid, seed, nwalkers, niter, burn,
               checkpoint=None, tag=""):
    """Flat, burned chain. `checkpoint` is a path to dump the raw chain to
    periodically; `tag` labels the heartbeat line.

    Both exist because `run_mcmc(progress=False)` is opaque and all-or-nothing.
    A 30-job sweep produced NOTHING when its parent shell was killed ~1 min in:
    the JSON is written only at exit, so three hours of compute left no trace,
    and while it ran there was no way to tell a slow chain from a hung one.
    shapefit's `run_emcee` has had both since S72; this is the BAO port.

    NOT ported: shapefit's convergence stop. That changes how long a chain runs
    and therefore what it measures, which is a science change, not a recovery
    one -- it should land deliberately and be scored, not smuggled in with a
    checkpoint.
    """
    import emcee, time
    ndim = len(names)
    rng = np.random.default_rng(seed)
    p0 = np.empty((nwalkers, ndim))
    for i, p in enumerate(names):
        if p in ("qiso", "qpar", "qper"):
            p0[:, i] = 1.0 + 0.02 * rng.standard_normal(nwalkers)
        elif p in ("sigmas", "sigmapar", "sigmaper"):
            p0[:, i] = np.maximum(fid[p] + 0.2 * rng.standard_normal(nwalkers), 0.2)
        else:
            p0[:, i] = fid[p] + 0.05 * rng.standard_normal(nwalkers)
    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)

    t0 = time.time()
    every = max(1, niter // 20)          # heartbeat at each 5%
    ckpt_every = max(50, niter // 20)
    n_done = 0
    for i, _ in enumerate(sampler.sample(p0, iterations=niter), start=1):
        n_done = i
        if i in (10, 50) or i % every == 0 or i == niter:
            el = time.time() - t0
            print(f"    {tag}seed {seed}: {i}/{niter} ({i / niter:.0%})  "
                  f"{el / 60:.1f} min elapsed, "
                  f"{el / i * (niter - i) / 60:.1f} min left, "
                  f"acc {np.mean(sampler.acceptance_fraction):.3f}", flush=True)
        if checkpoint is not None and i % ckpt_every == 0:
            # Written whole each time rather than appended: a torn checkpoint
            # is worse than a slightly stale one, and np.savez is atomic enough
            # at this cadence (~1/20 of the run) for the cost not to matter.
            np.savez(checkpoint, chain=sampler.get_chain(),
                     names=np.array(names), n_done=i, seed=seed, niter=niter,
                     acceptance=float(np.mean(sampler.acceptance_fraction)))
    # Burn a fraction of what RAN, not of what was requested -- they differ if
    # the loop is ever cut short.
    return sampler.get_chain()[int(burn * n_done):].reshape(-1, ndim)


# ===========================================================================
# fourier-space sweep (+ bundle cov → precision machinery)
# ===========================================================================
def _get_ntracers(data_release, tracer):
    """Delegates to util.ntracers (S80).

    Was a fourth private copy of this lookup, reading desi_data.csv straight
    from ~/data -- which the repo no longer ships to, so it would have failed on
    a fresh checkout while util.ntracers worked. Verified identical on all six
    DR1 bins before switching."""
    from util import ntracers
    return ntracers(tracer, data_release)


def _load_bundle(tracer):
    p = _LIK_DIR / _BUNDLES[tracer]
    with h5py.File(p, "r") as f:
        cov_xi = np.asarray(f["covariance/value"][...], dtype=np.float64)
        W = np.asarray(f["window/value"][...], dtype=np.float64)
        theory_ells, theory_s = [], []
        for k in sorted(f["window/theory"].keys(), key=lambda k: (not k.isdigit(), k)):
            if k.isdigit():
                theory_ells.append(int(f[f"window/theory/{k}/meta/ell"][()]))
                theory_s.append(np.asarray(f[f"window/theory/{k}/s"][...], dtype=np.float64))
    return cov_xi, W, theory_ells, theory_s


def _hankel_matrix(ell, k, dk, s):
    sign = (1j ** ell).real
    H = np.empty((len(s), len(k)), dtype=np.float64)
    for i, si in enumerate(s):
        H[i, :] = sign * (k ** 2) * spherical_jn(ell, k * si) * dk / (2.0 * np.pi ** 2)
    return H


def _build_M(W, theory_ells, theory_s_per_ell, pipe_ells, k_centers, dk):
    n_k = len(k_centers)
    n_pipe = n_k * len(pipe_ells)
    n_per = [len(s) for s in theory_s_per_ell]
    H_block = np.zeros((sum(n_per), n_pipe), dtype=np.float64)
    row = 0
    for it, te in enumerate(theory_ells):
        if te in pipe_ells:
            ip = pipe_ells.index(te)
            H_ell = _hankel_matrix(te, k_centers, dk, theory_s_per_ell[it])
            H_block[row:row + n_per[it], ip * n_k:(ip + 1) * n_k] = H_ell
        row += n_per[it]
    return W @ H_block


def _precision_from_cov_xi(cov_xi, M, regularize=1e-10):
    C = 0.5 * (cov_xi + cov_xi.T)
    ridge = regularize * np.trace(C) / C.shape[0]
    C_inv = np.linalg.inv(C + ridge * np.eye(C.shape[0]))
    C_inv = 0.5 * (C_inv + C_inv.T)
    P = M.T @ C_inv @ M
    return 0.5 * (P + P.T)



def _fast_marg(likelihood, observable, phys_names, bb_names, fid):
    """Closed-form marginalisation over the LINEAR broadband, as
    `config_space._chi2_marg` does -- instead of desilike's `derived='.marg'`.

    S104. Profiling a windowed LRG2 chain: 115 ms per likelihood call, of which
    `desilike.likelihoods.base._solve` is 97% and a JAX Jacobian (jacfun ->
    vmap -> _jvp) is 78%. That Jacobian is d(model)/d(al) -- and the model is
    LINEAR in al, which is the whole premise of marginalising them. So it is
    the fixed broadband design matrix, rebuilt 192,000 times per chain, each
    rebuild evaluating the model ~19 times.

    Here it is built ONCE, exactly (linear => one finite difference is exact):

        BB[:, i] = model(al_i = 1) - model(al = 0)

    and the marginalisation is the closed form

        chi2(theta) = r'C^-1 r - b' A^-1 b,   A = BB' C^-1 BB,  b = BB' C^-1 r

    with r = d - m(theta). A is CONSTANT (fixed basis, fixed covariance), so it
    is Cholesky-factorised once, and `ln det A` -- the term separating true
    marginalisation from profiling -- is an additive constant that cancels in
    the posterior. This is the same identity `_chi2_marg` relies on.

    Returns (chi2_of_theta, n_bb).
    """
    from scipy.linalg import cho_factor, cho_solve
    d = np.asarray(observable.flatdata, dtype=np.float64)
    C_inv = np.asarray(likelihood.precision, dtype=np.float64)
    # PRIOR PRECISION on the solved coefficients. Omitting it does NOT cancel:
    # chi2_fast - chi2_desilike = b'(A'^-1 - A^-1) b depends on theta through b,
    # so a missing Lambda shows up as a VARYING difference (measured: 0.85 in
    # chi2) rather than the constant ln det A offset. The priors are wide
    # (norm scale 1e4) which is exactly why this looked negligible and is not.
    _pr = {str(q): q.prior for q in likelihood.all_params}
    lam = np.zeros(len(bb_names))
    for i, n in enumerate(bb_names):
        sc = getattr(_pr.get(n), "scale", None)
        if sc:
            lam[i] = 1.0 / float(sc) ** 2
    zero = {n: 0.0 for n in bb_names}
    base = {n: float(fid[n]) for n in phys_names}

    def _model(over):
        likelihood(**{**base, **zero, **over})
        return np.asarray(observable.flattheory, dtype=np.float64)

    m0 = _model({})
    BB = np.empty((m0.size, len(bb_names)), dtype=np.float64)
    for i, n in enumerate(bb_names):
        BB[:, i] = _model({n: 1.0}) - m0

    M = BB.T @ C_inv                    # (n_bb, n_data)
    cho = cho_factor(BB.T @ (C_inv @ BB) + np.diag(lam))
    def chi2(theta):
        m = _model(dict(zip(phys_names, theta)))
        r = d - m
        b = M @ r
        return float(r @ (C_inv @ r) - b @ cho_solve(cho, b))
    return chi2, len(bb_names)


def _sweep_fourier(tracer, covs, seeds, nwalkers, niter, burn, *,
                   fast_marg=True,
                   data_release, omega_m, hrdrag, alpha_low, alpha_high, apmode_arg,
                   save_chain, windowed=False, marg_linear=False,
                   cov_dir=None, cov_at="fiducial"):
    """{cov: {seed: {DH,DM,DV}}} for the Fourier-space (desilike-P) frame.

    `cov_dir` pins the covariance to matrices on disk while `--cosmology` moves
    the theory and the synthetic mock: DERIVATIVES at the MAP, COVARIANCE at
    the fiducial, which is DESI's own setup and what §102 measured.
    Without it one `theta` drives all three and a chain can only move them
    together, which is why that cell existed at Fisher level and nowhere else.

    Files are `<cov_dir>/cov_<TRACER>.npz` carrying `cov`, as
    `dump_fiducial_cov.py` writes on the shapefit side. Incompatible with
    `--cov bundle`, which replaces the covariance itself.
    """
    from tracer_forecast_emulator.bao import core as pc

    apmode = ("qiso" if tracer in _ISO else "qparqper") if apmode_arg == "auto" else apmode_arg
    out = {}
    for cov in covs:
        # The bundle cov is DESI's own DR1 measurement, so its geometry is DR1
        # regardless of what release the analytic side is asked for.
        area = tracer_area(tracer, "dr1" if cov == "bundle" else data_release)
        print(f"\n{'=' * 70}\n  {tracer}  (fourier, cov={cov}, apmode={apmode}, "
              f"area={area:.0f})\n{'=' * 70}")

        theta, hrdrag_eff = pc._to_bao_cosmo_params(
            {**pc.PARAM_DEFAULTS, "Om": omega_m, "hrdrag": hrdrag})
        cfg = get_tracer_config(tracer, data_release=data_release)
        # z_eff is DERIVED at the chain's N, as the Fourier training labels
        # derive it (fourier_space.fisher_sigma_task passes z_eff=None). It was
        # pinned to tracers.yaml, which put the chains at a different redshift
        # from the Fisher series they are plotted beside (bao/§124).
        _rel = "dr1" if cov == "bundle" else data_release
        _n_chain = _get_ntracers(_rel, tracer)
        _z_chain = effective_redshift(tracer, n_tracers=_n_chain, data_release=_rel)
        print(f"  z_eff = {_z_chain:.5f} (derived at N={_n_chain:.0f}; "
              f"tracers.yaml {float(cfg['z_eff']):.5f})", flush=True)
        _wm = None
        if windowed:
            if cov == "bundle":
                raise SystemExit(
                    "--windowed is incompatible with --cov bundle: the bundle path "
                    "REPLACES the covariance with M^T cov_xi^-1 M, so a windowed "
                    "Gaussian would be built and then discarded, leaving only "
                    "windowed derivatives -- the half-set core.py refuses.")
            from tracer_forecast_emulator.bao import windowed_cov as _wc
            from util import thecov_kernel_path
            _kp = thecov_kernel_path(tracer, 1.0, 0.01, "bao", 0.30)
            if not _kp.exists():
                raise FileNotFoundError(
                    f"no thecov kernel for {tracer} at kmax=0.3: {_kp}. Build it "
                    f"before running a windowed chain; this refuses to fall back "
                    f"to an unwindowed likelihood.")
            _wm = _wc.bao_fit_wmatrix(tracer, kmax=core.LABEL_KMAX_COV, apmode=apmode)
        # Load ONCE per tracer, not inside `_fresh()`, which runs
        # per seed. Refuses `--cov bundle`, which substitutes its own precision
        # further down and would silently discard this.
        _cov_ovr = None
        if cov_dir is not None:
            if cov == "bundle":
                raise SystemExit(
                    "--cov-dir is incompatible with --cov bundle: the bundle "
                    "path REPLACES the precision with M^T cov_xi^-1 M, so the "
                    "override would be built and then discarded.")
            _cp = Path(cov_dir) / f"cov_{tracer}.npz"
            if not _cp.exists():
                raise FileNotFoundError(
                    f"no covariance for {tracer} in {cov_dir}: {_cp}")
            with np.load(_cp, allow_pickle=True) as _z:
                _cov_ovr = np.asarray(_z["cov"], dtype=np.float64)
                _stamp = {k: str(_z[k]) for k in ("cosmo", "windowed") if k in _z}
                _zf = float(_z["z_eff"]) if "z_eff" in _z else None
            print(f"  cov_override {_cov_ovr.shape} from {_cp.name}  {_stamp}")
            # The derivatives and the covariance must agree on the window --
            # core.py refuses the half-set for the same reason.
            # Same for the redshift. The derived z_eff at the fiducial is the
            # chain's own (it depends on N, not cosmology), so a file dumped
            # before bao/§124 -- no stamp, pinned yaml z_eff -- is refused.
            if _zf is None or abs(_zf - _z_chain) > 1e-9:
                raise SystemExit(
                    f"cov_override {_cp.name} was built at z_eff={_zf} but this "
                    f"chain derives {_z_chain:.6f}. Re-dump it with "
                    f"dump_fiducial_cov.py (unstamped files predate bao/§124).")
            if _stamp.get("windowed") not in (None, str(bool(windowed))):
                raise SystemExit(
                    f"cov_override was built windowed={_stamp['windowed']} but "
                    f"this run is windowed={bool(windowed)}.")
        elif cov_at == "fiducial" and cov != "bundle" and (
                abs(omega_m - pc.resolve_cosmology("fiducial")["Om"]) > 1e-12
                or abs(hrdrag - pc.resolve_cosmology("fiducial")["hrdrag"])
                > 1e-9):
            # DESI's configuration, and the DEFAULT: theory and synthetic mock
            # at --cosmology, covariance at the fiducial (§102).
            #
            # Built here rather than read from disk so the default needs no
            # `dump_fiducial_cov.py` run first; --cov-dir stays the faster path
            # when the matrices already exist, and wins over this.
            #
            # `--cov bundle` is excluded: that path substitutes its own
            # precision below and would discard this. It is also already the
            # fiducial half by definition -- DESI's measured matrix does not
            # move with our cosmology.
            _thf, _hrf = pc._to_bao_cosmo_params(
                {**pc.PARAM_DEFAULTS, **pc.resolve_cosmology("fiducial")})
            _nf = _get_ntracers(data_release, tracer)
            _if = pc.build_bao_likelihood(
                N_tracers=_nf,
                theta_cosmo=_thf, hrdrag=_hrf, tracer_bin=tracer,
                zrange=cfg["zrange"],
                z_eff=effective_redshift(tracer, n_tracers=_nf,
                                         data_release=data_release),
                area=area,
                apmode=apmode, wmatrix=_wm, windowed_cov=bool(windowed))
            _cov_ovr = np.array(_if["cov_components"]["C_total"], dtype=float)
            print(f"  {tracer}: cov built at FIDUCIAL, theory at "
                  f"Om={omega_m:.5f} (--cov-at fiducial) {_cov_ovr.shape}",
                  flush=True)

        # Rebuild the likelihood FOR EVERY SEED. desilike's pipeline is
        # JAX-traced, and reusing one likelihood across successive samplers
        # leaks a tracer out of its transformation scope --
        # jax.errors.UnexpectedTracerError on the second chain, after the first
        # one has already succeeded. Rebuilding is the only reliable reset; the
        # window kernels and randoms are cached in-process, so it is cheap after
        # the first call.
        def _fresh():
            info = pc.build_bao_likelihood(
                N_tracers=_n_chain,
                theta_cosmo=theta, hrdrag=hrdrag_eff, tracer_bin=tracer,
                zrange=cfg["zrange"], z_eff=_z_chain, area=area, apmode=apmode,
                wmatrix=_wm, windowed_cov=bool(windowed),
                cov_override=_cov_ovr)
            likelihood = info["likelihood"]
            template = info["template"]

            if cov == "bundle":
                obs = info["observable"]
                cov_xi, W, th_ells, th_s = _load_bundle(tracer)
                k = np.asarray(obs.k[0], dtype=np.float64)
                dk = float(np.mean(np.diff(k)))
                pipe_ells = [int(l) for l in obs.ells]
                M = _build_M(W, th_ells, th_s, pipe_ells, k, dk)
                prec = _precision_from_cov_xi(cov_xi, M)
                print(f"  M {M.shape}, cov_ξ {cov_xi.shape}, precision {prec.shape}; "
                      f"bundle ells {th_ells}, pipe ells {pipe_ells}")
                likelihood.precision = np.asarray(prec, dtype=np.float64)
                if hasattr(likelihood, "_precision_input"):
                    likelihood._precision_input = likelihood.precision.copy()
                if hasattr(likelihood, "precision_hartlap2007"):
                    likelihood.precision_hartlap2007 = likelihood.precision.copy()

            ap_params = ["qiso"] if apmode == "qiso" else ["qpar", "qper"]
            for p in ap_params:
                likelihood.all_params[p].update(
                    prior={"dist": "uniform", "limits": [alpha_low, alpha_high]},
                    ref={"dist": "norm", "loc": 1.0, "scale": 0.02})
            if marg_linear and not fast_marg:
                _n = 0
                for prm in likelihood.all_params:
                    if (str(prm.name)[:2] in ("al", "bl")
                            and prm.varied and not prm.derived):
                        prm.update(derived=".marg")
                        _n += 1
                print(f"  analytic marginalisation: {_n} linear broadband "
                      f"solved (desilike .marg)", flush=True)
            return info, likelihood, template, ap_params

        info, likelihood, template, ap_params = _fresh()
        # S103: hrdrag must set r_d; see core.fid_over_rd.
        DH, DM, DV = core.fid_over_rd(template, info["rd"] * core._H_FID)
        ref = _recon_ref(tracer, DH, DM, DV)

        out[cov] = {}
        for seed in seeds:
            # Drive RAW emcee, exactly as `_sweep_config` and shapefit's
            # `mcmc.py` do, instead of desilike's EmceeSampler.
            #
            # desilike's sampler assembles chains that carry every parameter
            # including the SOLVED ones, and that assembly is what breaks under
            # `derived='.marg'`: parameter.py:2123 fails reshaping the solved
            # array (al2_6 unwindowed, al2_7 windowed). shapefit marginalises
            # the same way and never hits it, because it only ever asks the
            # likelihood for a scalar. Going through the likelihood directly
            # also retires the API churn that killed this path from
            # 2026-07-26 (n_walkers/rng/max_steps) and the JAX chain-assembly
            # tracer leak, both of which lived in the sampler wrapper.
            if seed != seeds[0]:
                info, likelihood, template, ap_params = _fresh()
            names = [str(q) for q in likelihood.varied_params]
            priors = [q.prior for q in likelihood.varied_params]
            fid = {str(q): float(q.value) for q in likelihood.varied_params}
            _fast = None
            if marg_linear and fast_marg:
                _bb = [n for n in names if n[:2] in ("al", "bl")]
                names = [n for n in names if n not in _bb]
                priors = [q.prior for q in likelihood.varied_params
                          if str(q) in set(names)]
                _fast, _nbb = _fast_marg(likelihood, info["observable"],
                                         names, _bb, fid)
                print(f"  analytic marginalisation: {_nbb} linear broadband "
                      f"solved (closed form, S104)", flush=True)

            def _log_prob(x, _names=names, _priors=priors, _lik=likelihood):
                lp = 0.0
                for xi, pr in zip(x, _priors):
                    try:
                        lpi = pr(xi)
                    except Exception:
                        return -np.inf
                    if not np.isfinite(lpi):
                        return -np.inf
                    lp += lpi
                try:
                    if _fast is not None:
                        # closed form returns a pure chi2, so `lp` is the only
                        # prior contribution -- add it.
                        ll = -0.5 * _fast(x) + lp
                    else:
                        # S104b: desilike's __call__ returns the log-POSTERIOR,
                        # not the log-likelihood (likelihoods/base.py:412
                        # `return self.loglikelihood + self.logprior`). Adding
                        # `lp` on top DOUBLE COUNTS every sampled prior, which
                        # is what this path did. Measured: lik() - (-chi2/2)
                        # equals sum(logprior) EXACTLY at every point. Gaussian
                        # priors of scale 2 on sigmas/sigmapar/sigmaper then act
                        # as scale 1.414, over-constraining the nuisances and
                        # making sigma(q) too TIGHT.
                        ll = float(_lik(**dict(zip(_names, x))))
                except Exception:
                    return -np.inf
                if not np.isfinite(ll):
                    return -np.inf
                return ll

            print(f"  emcee: {nwalkers} walkers × {niter} iter, seed={seed}, "
                  f"{len(names)} sampled dims", flush=True)
            _tag0 = ("_win" if windowed else "") + ("_marg" if marg_linear else "")
            _stem = f"{tracer}_{data_release}_{cov}{_tag0}_seed{seed}"
            _base = _chain_base(save_chain, _stem)
            _ck = _base.with_name(f"{_base.stem}_partial{_base.suffix}")
            _ck.parent.mkdir(parents=True, exist_ok=True)
            flat = _run_emcee(_log_prob, names, fid, seed, nwalkers, niter, burn,
                              checkpoint=_ck, tag=f"{tracer}/{cov} ")
            if save_chain:
                # Moving off desilike's sampler orphaned this flag -- it was
                # accepted and wrote nothing, the same silent no-op the
                # --marg-linear guard below refuses. Raw emcee hands back the
                # burned flat chain, so save that plus the column names; the
                # summarised triplet cannot answer per-parameter questions
                # (recovery ratios, tau) and those are the whole point of
                # keeping chains.
                _cp = _base
                np.savez_compressed(_cp, chain=flat, names=np.array(names),
                                    burn=burn, niter=niter, nwalkers=nwalkers)
                print(f"    saved chain -> {_cp.name}  {flat.shape}", flush=True)
                if _ck.exists():
                    _ck.unlink()   # the final chain supersedes the checkpoint
            samples = {p: flat[:, names.index(p)] for p in ap_params}
            sig = _reduce_sigmas(samples, apmode, DH, DM, DV)
            out[cov][str(seed)] = sig
            _print_seed(tracer, cov, seed, sig, ref)
    return out


# ===========================================================================
# CLI
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", choices=["config", "fourier"], required=True,
                    help="config = native-ξ frame; fourier = desilike-P frame.")
    ap.add_argument("--tracers", nargs="+", default=_TRACERS, choices=_TRACERS)
    ap.add_argument("--cov", default="both",
                    choices=["both", "gaussxi", "analytic", "bundle"],
                    help="config: gaussxi|bundle|both;  fourier: analytic|bundle|both.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--nwalkers", type=int, default=None,
                    help="default 48 (config) / 64 (fourier).")
    ap.add_argument("--max-iterations", type=int, default=3000)
    ap.add_argument("--burnin-frac", type=float, default=0.3)
    # fourier-only knobs (ignored for --space config)
    ap.add_argument("--data-release", choices=list(_DATA_RELEASES), default="dr1",
                    help="[fourier] survey area for analytic cov (bundle forces dr1).")
    ap.add_argument("--apmode", choices=["auto", "qparqper", "qiso"], default="auto",
                    help="[fourier] auto = qiso for BGS/QSO, qparqper otherwise.")
    ap.add_argument("--cosmology", choices=sorted(core.COSMOLOGIES),
                    default="fiducial",
                    help="Where the THEORY is evaluated, for BOTH frames. "
                         "dr1_map is DESI's published BAO-alone MAP "
                         "(core.DR1_BESTFIT). In fourier this also moves the "
                         "MOCK, since desilike builds the data vector from the "
                         "theory -- moving one without the other is the "
                         "mismatch S102 is about. Config has no synthetic data "
                         "vector: it fits DESI's real xi, so the cosmology sets "
                         "the template alone. The thecov kernels and the window "
                         "stay fiducial either way (S102: worth 0.4-0.6%%, "
                         "against a ~16%% derivative effect).")
    ap.add_argument("--cov-at", choices=["fiducial", "cosmology"],
                    default="fiducial",
                    help="[fourier] which cosmology the COVARIANCE is built "
                         "at, independently of --cosmology, which places the "
                         "theory and the synthetic mock. 'fiducial' (DEFAULT) "
                         "is DESI's own setup (§102): their sigmas carry a "
                         "mock covariance built at AbacusSummit c000 that "
                         "CANNOT follow their best fit. Measured as a chain it "
                         "lowers sigma ~1%% coherently, 12 of 14 channels "
                         "(§114). 'cosmology' is the old behaviour, both "
                         "halves moving together. Config space ignores it: "
                         "fitting DESI's real xi already puts the covariance "
                         "at the fiducial and the theory at the MAP.")
    ap.add_argument("--cov-dir", default=None,
                    help="[fourier] pin the covariance to "
                         "<dir>/cov_<TRACER>.npz while --cosmology moves the "
                         "theory and the synthetic mock -- derivatives at the "
                         "MAP with the covariance at the fiducial, DESI's own "
                         "setup (§102), which until now could not be run as a "
                         "CHAIN because one theta drove theory, mock and "
                         "covariance together. §102 put it at 0.4-0.6%% at "
                         "FISHER level against a ~16%% derivative effect; "
                         "measured as a chain it is ~1%% (§114), and that gap "
                         "is not yet explained. Equivalent to the --cov-at "
                         "fiducial default, but reuses matrices from "
                         "dump_fiducial_cov.py instead of rebuilding one per "
                         "job. Incompatible with --cov bundle.")
    ap.add_argument("--omega-m", type=float, default=None,
                    help="[fourier] override --cosmology's Om")
    ap.add_argument("--hrdrag", type=float, default=None,
                    help="[fourier] override --cosmology's hrdrag")
    ap.add_argument("--alpha-low", type=float, default=0.8, help="[fourier] AP prior.")
    ap.add_argument("--alpha-high", type=float, default=1.2, help="[fourier] AP prior.")
    ap.add_argument("--no-fast-marg", action="store_true",
                    help="[fourier] use desilike's `derived='.marg'` rather "
                         "than the closed form. 18x slower (96 ms vs 5.3 ms "
                         "per call) because it rebuilds a CONSTANT design "
                         "matrix by autodiff every call. VALIDATED equivalent: "
                         "the two chi2 differ by a constant to 4.6e-11 (the "
                         "ln det A separating profiling from marginalising), "
                         "and the closed form matches brute-force minimisation "
                         "over the 18 coefficients. Kept for re-validation.")
    ap.add_argument("--marg-linear", action="store_true",
                    help="[fourier] solve the LINEAR broadband (al*/bl*) "
                         "analytically via desilike `derived='.marg'` instead of "
                         "sampling them, as shapefit S142 does for its EFT "
                         "nuisances. They enter the model linearly, so their "
                         "posterior is exactly Gaussian and the marginalisation "
                         "is exact -- and here they are 18 of 25 sampled "
                         "dimensions, which emcee's stretch move explores badly. "
                         "The config path has always done this (config_space."
                         "_chi2_marg), which is why it converges and this does "
                         "not. Validation: for linear parameters the Fisher is "
                         "EXACT, so sigma_MCMC/sigma_Fisher must be 1.")
    ap.add_argument("--out", default=None,
                    help="Write to this path instead of mcmc_<space>[_windowed].json. "
                         "Use it for smoke tests -- short chains are unconverged and "
                         "must never land in a production cache.")
    ap.add_argument("--windowed", action="store_true",
                    help="[fourier] convolve BOTH the derivatives and the Gaussian "
                         "covariance with DESI's survey window (pypower wmatrix + "
                         "thecov kernels), matching `comparison_plots --windowed`. "
                         "Requires a cached kernel per tracer and RAISES if absent, "
                         "so an unwindowed chain can never be mislabelled as "
                         "windowed. Writes mcmc_fourier_windowed.json, NOT the "
                         "unwindowed file -- the two must never share a cache. "
                         "Incompatible with --cov bundle, which replaces the "
                         "covariance wholesale.")
    ap.add_argument("--save-chain", type=Path, default=None, nargs="?",
                    const=True,
                    help="[fourier] save the burned flat chain + column names to "
                         "chains_fourier/{tracer}_{release}_{cov}[_win][_marg]_seed{seed}.npz. "
                         "Per-parameter widths are needed for recovery ratios and tau; "
                         "the summarised triplet cannot give them.")
    args = ap.parse_args()

    # Resolve ONCE. --omega-m/--hrdrag stay as escape hatches for a cosmology
    # with no name, but they override the named one rather than sitting beside
    # it -- two sources of truth for the same number is how the fiducial ended
    # up defined in three places.
    args.cosmology_name = (args.cosmology if isinstance(args.cosmology, str)
                           else "custom")
    _cos = core.resolve_cosmology(args.cosmology)
    if args.omega_m is not None:
        _cos["Om"] = args.omega_m; args.cosmology_name = "custom"
    if args.hrdrag is not None:
        _cos["hrdrag"] = args.hrdrag; args.cosmology_name = "custom" 
    args.omega_m, args.hrdrag = _cos["Om"], _cos["hrdrag"]
    args.cosmology = _cos
    if _cos != core.FID_COSMOLOGY:
        print(f"  cosmology: {_cos}  (NOT the fiducial -- the kernels and "
              f"window stay fiducial regardless)", flush=True)

    # A flag that is accepted and does nothing is the failure mode shapefit's
    # CHANGELOG calls out by name (--windowed-cov, --moves, --pool: "fails
    # silently, looks configured, and burns the run"). Config marginalises its
    # broadband unconditionally in `config_space._chi2_marg`, so there is
    # nothing here for --marg-linear to switch on, and accepting it would
    # imply the run differed from one without it.
    if args.save_chain and args.space != "fourier":
        raise SystemExit(
            "--save-chain is fourier-only: `_sweep_config` does not save chains, "
            "so passing it here writes nothing while implying a chain was kept.")
    if args.marg_linear and args.space != "fourier":
        raise SystemExit(
            "--marg-linear is fourier-only. The config path ALREADY solves its "
            "broadband analytically (config_space._chi2_marg, unconditional), "
            "so this flag would change nothing while implying it had.")
    valid = _COVS[args.space]
    covs = list(valid) if args.cov == "both" else [args.cov]
    bad = [c for c in covs if c not in valid]
    if bad:
        ap.error(f"--cov {bad[0]} invalid for --space {args.space} "
                 f"(choose from {valid + ['both']}).")
    nwalkers = args.nwalkers if args.nwalkers is not None else (48 if args.space == "config" else 64)

    # Windowed chains get their OWN file. Merging them into mcmc_fourier.json
    # would leave a cache whose entries were sampled from different likelihoods
    # with nothing on the record to say which -- the exact confusion the
    # `--windowed` guards exist to prevent.
    _suffix = "_windowed" if getattr(args, "windowed", False) else ""
    # `--out` exists because a short smoke run silently overwrote the production
    # mcmc_fourier.json with an unconverged 400-iteration value (recovered from
    # git). Tests should point somewhere else rather than rely on that luck.
    out_path = (Path(args.out) if getattr(args, "out", None)
                else _HERE / f"mcmc_{args.space}{_suffix}.json")
    combined = json.loads(out_path.read_text()) if out_path.exists() else {}
    combined["_meta"] = {
        "source": f"mcmc.py --space {args.space}"
                  + (" --windowed" if getattr(args, "windowed", False) else "")
                  + " (full seed sweep)",
        "windowed": bool(getattr(args, "windowed", False)),
        # S103b: WITHOUT this a dr1_map sweep is indistinguishable from a
        # fiducial one -- same `windowed` flag, newer timestamp -- so
        # `_resolve_mcmc` would silently serve it to every plot.
        "cosmology": getattr(args, "cosmology_name", "fiducial"),
        # Same reasoning: without this a fiducial-covariance sweep is
        # indistinguishable from a plain dr1_map one -- same cosmology stamp,
        # same windowed flag.
        "cov_dir": getattr(args, "cov_dir", None),
        "cov_at": getattr(args, "cov_at", "fiducial"),
        "generated": _dt.date.today().isoformat(),
        "settings": f"seeds={args.seeds}, nwalkers={nwalkers}, "
                    f"max_iter={args.max_iterations}, burnin={args.burnin_frac}"
                    + (f", bb_basis={_BB_BASIS}" if args.space == "config" else ""),
        "note": ("config: gaussxi = analytic Grieb cov, bundle = DESI RascalC. "
                 if args.space == "config" else
                 "fourier: analytic = pipeline Gaussian cov, bundle = DESI RascalC cov_ξ substitution. ")
                + "qiso (BGS,QSO): DV only. Per tracer: {cov: {seed: {DH,DM,DV}}}.",
    }
    for t in args.tracers:
        if args.space == "config":
            sweep = _sweep_config(t, covs, args.seeds, nwalkers,
                                  args.max_iterations, args.burnin_frac,
                                  data_release=args.data_release,
                                  cosmology=args.cosmology)
        else:
            sweep = _sweep_fourier(t, covs, args.seeds, nwalkers,
                                   args.max_iterations, args.burnin_frac,
                                   data_release=args.data_release, omega_m=args.omega_m,
                                   hrdrag=args.hrdrag, alpha_low=args.alpha_low,
                                   alpha_high=args.alpha_high, apmode_arg=args.apmode,
                                   save_chain=args.save_chain,
                                   windowed=args.windowed,
                                   marg_linear=args.marg_linear,
                                   fast_marg=not args.no_fast_marg,
                                   cov_dir=args.cov_dir,
                                   cov_at=args.cov_at)
        # merge per cov so a partial --cov run doesn't wipe the other cov's sweep
        combined.setdefault(t, {}).update(sweep)
        # Provenance PER (tracer, cov), not just in the file-level `_meta`.
        # A partial re-run (`--cov bundle` alone, one tracer) merges into an
        # existing cache, so a single file-level date asserts "generated today"
        # over entries that may be months old -- worse than no claim at all,
        # because it is an affirmative one. Seed keys are numeric strings, so
        # "_meta" cannot collide with them.
        for _cov in sweep:
            combined[t][_cov]["_meta"] = {
                "generated": _dt.date.today().isoformat(),
                "windowed": bool(getattr(args, "windowed", False)),
                "cosmology": getattr(args, "cosmology_name", "fiducial"),
                "cov_dir": getattr(args, "cov_dir", None),
                "cov_at": getattr(args, "cov_at", "fiducial"),
                "space": args.space,
                "z_eff": "derived",
                "settings": f"seeds={args.seeds}, nwalkers={nwalkers}, "
                            f"max_iter={args.max_iterations}, "
                            f"burnin={args.burnin_frac}"
                            + (f", bb_basis={_BB_BASIS}"
                               if args.space == "config" else ""),
            }
        out_path.write_text(json.dumps(combined, indent=2))
        print(f"wrote {t} -> {out_path.name}")


if __name__ == "__main__":
    main()
