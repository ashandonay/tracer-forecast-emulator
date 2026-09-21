#!/usr/bin/env python
"""MCMC on the ShapeFit likelihood, to test the Fisher approximation.

Our forecast targets come from a Fisher matrix -- the Gaussian approximation of
the likelihood AT THE PEAK. DESI's published 4x4 (2411.12021 Appendix A) is a
"Gaussian approximation of the ShapeFit covariances" fitted to an MCMC MARGINAL
posterior. Those are different objects whenever the likelihood is non-Gaussian
in the nuisance directions, and DESI say so explicitly (Section 4.5):

  - PWE (prior weight effect): the prior pulls away from what the data prefer.
  - PVE (prior volume effect): "for non-Gaussian likelihoods with partially
    degenerate parameters this can shift the peak of the marginal posterior away
    from the most-likely value".

A Fisher matrix cannot produce either -- it is by construction the curvature at
the peak. So a mismatch in the compressed covariance is EXPECTED at some level,
and this driver measures how much.

Motivation (shapefit CHANGELOG S57): every rho involving `m` is under-predicted
against DESI (mean |rho| ratio 0.356) while every rho not involving `m` is
over-predicted (1.399), with sigma(m) itself the best-matching of the four.
Three explanations were checked and eliminated first -- we already run
velocileptors REPT (S22), our counterterm priors are DESI's N(0, 12.5) exactly,
and `dn` is already fixed as DESI fix it. Projection effects are what is left.

Usage (from shapefit/, emulator env):
    python mcmc.py --tracers LRG2                     # one tracer, one seed
    python mcmc.py --tracers LRG2 ELG2 --seeds 1 2 3  # seed sweep
    python mcmc.py --tracers LRG2 --save-chain out.npz

Seed-sweep before trusting any single number: bao CHANGELOG and
`feedback_mcmc_chain_noise_sparse_tracers` both record that per-seed scatter is
the thing that bites, and it is worst for the sparse tracers.
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

warnings.filterwarnings("ignore")

from desilike_emulator.shapefit import core as sf_core
from desilike_emulator.shapefit import fourier_space as fs
from desilike_emulator.shapefit import desi_reference as dr
from util import ntracers

_TRACERS = ("BGS", "LRG1", "LRG2", "LRG3", "ELG2", "QSO")
_PARAMS = ("qiso", "qap", "f_sigmar", "m")
_PAIRS = ("qiso_qap", "qiso_f_sigmar", "qiso_m",
          "qap_f_sigmar", "qap_m", "f_sigmar_m")

# One copy, in core (S161): mcmc, the mean generator, validate_forecast and the
# fixed-template analysis all resolve the fiducial from the same dict.
FID = sf_core.FIDUCIAL_SAMPLE


def cosmology(which: str) -> Dict[str, float]:
    """Input cosmology for the likelihood build.

    "fiducial"  DESI's AbacusSummit c000, what S57/S63 ran at.
    "dr1_map"   DESI's published ShapeFit-alone MAP (S70). Better motivated --
                the data was taken in the real universe, not the fiducial one --
                and worth +1.4 to +3.4% on sigma, uniformly toward DESI (S71).

    ⚠ Neither is exactly DESI's configuration. Their sigma come from an EZmock
    covariance built at the FIDUCIAL, with only the theory at the best fit;
    `build_shapefit_likelihood` uses one cosmology for both. See S71's table --
    the covariance-at-fiducial / derivatives-at-MAP case is unmeasured and its
    sign is not predictable from the other two.
    """
    if which == "fiducial":
        return dict(FID)
    if which == "dr1_map":
        return dr.dr1_bestfit_cosmology()
    raise ValueError(f"cosmology must be 'fiducial' or 'dr1_map', got {which!r}")


# ---------------------------------------------------------------------------
# The counterterms and stochastic terms enter the model LINEARLY -- P_gg is a
# linear function of alpha0, alpha2, SN0, SN2 at fixed bias and cosmology -- so
# desilike can marginalise them in closed form (`derived='.marg'`) instead of
# sampling them. The biases b1p/b2p/bsp appear through products (b1b2, b2^2,
# b1bs) and cannot be.
#
# This is not an optimisation, it is a fix. S116: sampling all 11 gives tau
# that scales with chain length (148 at 1500 iters, 730 at 8000, iter_per_tau
# pinned at ~10.6 both times), acceptance 0.14, and one chain returning
# sigma(qiso) 2.65x the others. Those are the flattest directions in the
# posterior and removing them analytically is what the Fisher already does via
# the Schur complement -- so this also makes the two estimators marginalise the
# same way rather than differently.
_LINEAR_NUISANCES = ("alpha0p", "alpha2p", "alpha4p", "sn0p", "sn2p", "sn4p")


def _np_k(fc):
    """Fit-grid k of a forecast dict, for load_wmatrix."""
    import numpy as _np
    return _np.asarray(fc["info"]["observable"].k[0])


def build(tracer: str, theory: str = "rept", cosmo: str = "dr1_map",
          cov_override=None, marg_linear: bool = False, wmatrix=None,
          windowed_cov: bool = False, nuisance_fid=None,
          allow_mixed_window: bool = False):
    """Likelihood at the chosen cosmology (see `cosmology`) and this tracer's
    DR1 N.

    `cov_override` substitutes a covariance, holding theory, derivatives and
    marginalization fixed -- the same lever `compare_to_desi --check sigma`
    pulls. Added for S108: measuring whether the Fisher-vs-MCMC uplift changes
    when the covariance is WINDOWED, which cannot be answered by importing the
    uplift measured on the unwindowed one.

    `windowed_cov` swaps desilike's UNWINDOWED ObservablesCovarianceMatrix
    (Gaussian + SSC) for the thecov kernel construction. It did not exist until
    S135 and its absence is why every chain written before then -- run_s117,
    run_ours_win, run_s123_bundle -- sampled the UNWINDOWED covariance, however
    the surrounding prose described them. Ignored when `cov_override` is given,
    since the override IS the covariance.

    `wmatrix` convolves the DERIVATIVES, which every chain written before S128a
    did not do. S128a put that at 30.6% vs 16.9% on sigma. Note it is
    INDEPENDENT of `windowed_cov`: one windows the theory, the other the
    covariance, and passing `--window ours` alone gives a windowed theory
    against an unwindowed covariance. Pass `window_matrix.load_wmatrix(...)` for
    the thecov series, or `compare_to_desi.rotated_window(bundle)` alongside the
    bundle covariance for the DESI one.

    Note the Fisher's finding that the window barely moves rho (0.1385 ->
    0.1350, S128a) is a statement about CURVATURE and does not carry to the
    marginal posterior: convolution changes the degeneracy directions, and the
    priors bite differently along them. That is the question these chains
    answer and the Fisher cannot.
    """
    from desilike.theories.galaxy_clustering import (
        KaiserTracerPowerSpectrumMultipoles as _Kaiser)
    from desilike.theories.galaxy_clustering import (
        REPTVelocileptorsTracerPowerSpectrumMultipoles as _REPT)
    cls = {"kaiser": _Kaiser, "rept": _REPT}[theory]
    info = sf_core.build_shapefit_likelihood(
        N_tracers=float(ntracers(tracer, "dr1")),
        theta_cosmo=sf_core._to_shapefit_cosmo_params(
            {**cosmology(cosmo), "N_tracers": float(ntracers(tracer, "dr1"))}),
        tracer_bin=tracer,
        theory_cls=cls,
        theory_kwargs=sf_core.default_theory_kwargs(cls, tracer),
        wmatrix=wmatrix,
        cov_override=cov_override,
        windowed_cov=bool(windowed_cov) and cov_override is None,
        # S163: the builder refuses a half-set window pair. Chains for S149's
        # covariance-only corner are one, and ask for it explicitly.
        allow_mixed_window=allow_mixed_window,
        # S147: reaches the derivatives AND the covariance, unlike setting the
        # values on `all_params` after the build -- see core.py.
        nuisance_fid=nuisance_fid,
    )
    # S135: `windowed_cov` reached argparse but not `sweep()` for one run, and
    # the only symptom was a rerun that reproduced the previous numbers exactly
    # -- 5.7 h of sampling on the wrong likelihood, twice. Verify the covariance
    # that came back IS the one asked for, from the object rather than the flag.
    comps = set(info.get("cov_components", {}))
    if cov_override is not None:
        info["cov_label"] = "override"
    elif windowed_cov:
        # The windowed path drops SSC (S112); its presence means the unwindowed
        # ObservablesCovarianceMatrix was built instead.
        if "C_SSC" in comps:
            raise RuntimeError(
                "windowed_cov=True but the likelihood carries C_SSC, so the "
                "UNWINDOWED ObservablesCovarianceMatrix was built. The flag did "
                "not reach build_shapefit_likelihood (S135).")
        info["cov_label"] = "thecov-windowed"
    else:
        if "C_SSC" not in comps:
            raise RuntimeError(
                "windowed_cov=False but the likelihood has no C_SSC; the "
                "unwindowed path should always carry it (S112).")
        info["cov_label"] = "desilike-unwindowed+ssc"
    print(f"  covariance: {info['cov_label']}  (components: "
          f"{', '.join(sorted(comps))})", flush=True)

    if marg_linear:
        n = 0
        for prm in info["likelihood"].all_params:
            if str(prm.name) in _LINEAR_NUISANCES and prm.varied and not prm.derived:
                prm.update(derived=".marg")
                n += 1
        print(f"  analytic marginalisation: {n} linear nuisances solved", flush=True)
    return info


def _varied(likelihood):
    return [p for p in likelihood.all_params if p.varied and not p.derived]


def make_log_prob(likelihood, data_params=None):
    """(log_prob, names, fid) over the likelihood's varied parameters.

    Priors are taken from the parameters themselves, so the MCMC explores
    exactly the space the Fisher linearises -- otherwise the comparison
    measures a prior change rather than the Gaussian approximation.

    `data_params` MUST be `info["params"]`, the dict the DATA VECTOR was built
    at. Without it `fid` falls back to each parameter's `.value`, which is the
    theory class's DEFAULT, not the tracer's fiducial -- b1p defaults to 1.0
    while the data is built at 1.18 for LRG2. `run_emcee` seeds its walkers
    around `fid`, so every chain then started ~40 sigma from the peak in the
    amplitude direction and spent its length migrating rather than sampling.
    Measured: loglike -5921.8 at the defaults against exactly 0.0 at the true
    fiducial (S116). That is what produced tau scaling with chain length,
    acceptance ~0.14, and drifting widths.
    """
    params = _varied(likelihood)
    names = [str(p.name) for p in params]
    data_params = {str(k): float(v) for k, v in (data_params or {}).items()}
    fid = {str(p.name): float(data_params.get(str(p.name), p.value))
           for p in params}
    priors = [p.prior for p in params]

    def log_prob(x):
        lp = 0.0
        for xi, pr in zip(x, priors):
            try:
                lpi = pr(xi)
            except Exception:
                return -np.inf
            if not np.isfinite(lpi):
                return -np.inf
            lp += lpi
        try:
            ll = float(likelihood(**dict(zip(names, x))))
        except Exception:
            return -np.inf
        if not np.isfinite(ll):
            return -np.inf
        # S146. desilike's `__call__` returns the log-POSTERIOR, not the
        # log-likelihood: `likelihoods/base.py:413` is
        #     return self.loglikelihood.ravel()[0] + self.logprior.ravel()[0]
        # with `:374` folding in `pipeline.params.prior(...)` and `:364` the
        # solved parameters' priors. So `ll` ALREADY contains every prior, and
        # returning `lp + ll` -- which this did -- counted each sampled prior
        # twice. A Gaussian of width s applied twice acts as width s/sqrt(2).
        #
        # Uniform priors are unaffected (0 inside, -inf outside; doubling either
        # is a no-op), so the exposure is exactly the Gaussian-priored SAMPLED
        # parameters: b2p and bsp at norm(0, 5) under --marg-linear, and those
        # plus alpha0p/alpha2p/sn0p/sn2p without it. Solved parameters are NOT
        # doubled -- they are absent from `varied_params`, so `lp` never sees
        # them.
        #
        # Measured at Fisher level by narrowing b2p/bsp to 5/sqrt(2): sigma(m)
        # tightens 8.8-9.8%, fsr_frac 1.5-2.4%, and qiso/qap move <0.1%. The
        # signature is specific -- m too tight, BAO parameters untouched --
        # because the one-loop bias terms are degenerate with the ShapeFit slope
        # and nearly orthogonal to the dilations.
        #
        # `lp` is still computed above: it rejects out-of-range proposals before
        # an expensive likelihood call. It just must not be added.
        return ll

    return log_prob, names, fid


# emcee's pool pickles the FUNCTION it maps, and `make_log_prob` returns a
# closure over the likelihood, which will not pickle. On Linux (fork) a
# module-level wrapper over a module-level global works: fork copies the
# already-built likelihood into each worker, and this function pickles by name.
# Nothing is rebuilt per worker, which matters -- REPT setup is minutes.
_POOL_LOG_PROB = None


def _pool_log_prob(x):
    return _POOL_LOG_PROB(x)


def build_moves(name):
    """emcee proposal. 'stretch' is emcee's default; 'de' is the DE mix.

    S118. StretchMove draws its scale z from a FIXED distribution (a=2) with no
    ndim dependence, and pays for dimension through the (ndim-1)*log(z) Jacobian
    in the acceptance ratio -- which in 11 dimensions exponentially penalises any
    z away from 1, so the moves that survive are the tiny ones. High acceptance
    with small steps is a slow random walk: the S117 chains sit at acceptance
    0.32-0.41 with the ACF still 0.4 at lag 80.

    DEMove instead steps by the difference of two other walkers, scaled by
    2.38/sqrt(2*ndim) -- the standard optimal scaling for random-walk Metropolis,
    which DOES shrink with dimension. The difference vector is drawn from the
    ensemble's own difference distribution (covariance 2C), so proposals align
    with the stiff degeneracy rather than being scaled isotropically. Both moves
    are affine invariant, so this is orthogonal to the S117 walker-ball fix.
    """
    if name in (None, "stretch"):
        return None                      # emcee's default StretchMove
    if name == "de":
        from emcee.moves import DEMove, DESnookerMove
        return [(DEMove(), 0.8), (DESnookerMove(), 0.2)]   # emcee's own recipe
    raise ValueError(f"unknown moves {name!r}")


def run_emcee(log_prob, names, fid, seed, nwalkers, niter, burn,
              checkpoint=None, pool_size=None, p0_cov=None, moves=None):
    """Returns (chain, acceptance, tau_max).

    `tau_max` is the worst integrated autocorrelation time over the varied
    parameters, computed with tol=0 so it is returned even when the chain is
    too short to trust it. Compare it against niter: emcee's own rule of thumb
    is niter > 50*tau. It is the only convergence handle here, and an overnight
    run that turns out to be 10 tau long is worth knowing about.
    """
    import emcee
    ndim = len(names)
    rng = np.random.default_rng(seed)
    mu = np.array([fid[nm] for nm in names])

    # WALKER BALL (S117). emcee's stretch move proposes displacements along
    # the line between two walkers, so the ensemble IS the proposal
    # distribution -- it can only move well along directions it already
    # spans. The old hard-coded widths (0.1 for anything not listed) started
    # the ensemble ~70x too thin along alpha0p/alpha2p, whose posteriors are
    # ~5-7 wide. The run then spends its length inflating rather than
    # sampling, which shows up as tau growing in lockstep with chain length:
    # n/tau pinned at ~12 (all 11 sampled) and ~17 (analytically marginalized)
    # across 48 chains, so emcee's n > 50*tau stop can never fire.
    #
    # The Fisher covariance is the Laplace approximation of the very posterior
    # being sampled, so it is the right shape by construction. Affine
    # invariance does NOT rescue a mis-shaped start: it means performance is
    # invariant when target AND ensemble transform together, not that the
    # ensemble's shape is free.
    if p0_cov is not None:
        C = np.asarray(p0_cov, dtype=np.float64)
        C = 0.5 * (C + C.T)
        w, V = np.linalg.eigh(C)
        # Near-flat directions can come back <=0 from a Schur solve; floor
        # them rather than fail, so a single stiff direction cannot sink a run.
        floor = 1e-12 * max(float(w.max()), 1e-300)
        n_fix = int((w < floor).sum())
        if n_fix:
            print(f"    p0 ball: floored {n_fix} non-positive eigenvalue(s)",
                  flush=True)
        L = V @ np.diag(np.sqrt(np.clip(w, floor, None)))
        p0 = mu + rng.standard_normal((nwalkers, ndim)) @ L.T
        print(f"    p0 ball: Fisher covariance, {ndim} dims", flush=True)
    else:
        scale = {"qiso": 0.01, "qap": 0.02, "df": 0.03, "dm": 0.03,
                 "b1p": 0.05}
        p0 = np.empty((nwalkers, ndim))
        for i, nm in enumerate(names):
            sc = scale.get(nm, 0.1)
            p0[:, i] = fid[nm] + sc * rng.standard_normal(nwalkers)
    pool = None
    if pool_size and pool_size > 1:
        import multiprocessing as _mp
        global _POOL_LOG_PROB
        _POOL_LOG_PROB = log_prob
        pool = _mp.Pool(processes=pool_size)
        print(f"    emcee pool: {pool_size} workers", flush=True)
    sampler = emcee.EnsembleSampler(
        nwalkers, ndim, _pool_log_prob if pool else log_prob, pool=pool,
        moves=build_moves(moves))
    print(f"    moves: {moves or 'stretch'}", flush=True)

    # Heartbeat: a multi-hour run with no output is indistinguishable from a
    # hung one. Every 5% is cheap and makes the log auditable after the fact.
    #
    # CONVERGENCE STOP (S72). S63 ran a fixed 2500 and landed at 9-12 tau,
    # ~5x short of emcee's niter > 50*tau. Guessing a bigger fixed number is
    # the same mistake with a different constant: tau is not known in advance
    # and its ESTIMATE grows as the chain lengthens. So check periodically and
    # stop on emcee's standard two-part criterion -- long enough AND the tau
    # estimate has itself stopped moving.
    t0 = time.time()
    every = max(1, niter // 20)
    # Scales with the budget but stays small enough that a short smoke
    # run exercises the convergence branch instead of skipping it.
    check = max(50, niter // 40)
    tau_prev = np.inf
    tau = float("nan")
    converged_at = None
    n_done = 0
    for i, _ in enumerate(sampler.sample(p0, iterations=niter), start=1):
        n_done = i
        if i in (10, 25, 50) or i % every == 0 or i == niter:
            el = time.time() - t0
            print(f"    seed {seed}: {i}/{niter} ({i / niter:.0%})  "
                  f"{el / 60:.1f} min elapsed, {el / i * (niter - i) / 60:.1f} "
                  f"min left, acc {np.mean(sampler.acceptance_fraction):.3f}, "
                  f"tau {tau:.0f} ({i / tau:.1f}x)" if tau == tau else
                  f"    seed {seed}: {i}/{niter} ({i / niter:.0%})  "
                  f"{el / 60:.1f} min elapsed, "
                  f"acc {np.mean(sampler.acceptance_fraction):.3f}", flush=True)
        # Checkpoint the raw chain. A run with a 20k ceiling is ~2 days; a
        # reboot or a stray kill at hour 40 would otherwise lose everything,
        # since the JSON is only written when mcmc.py exits.
        if checkpoint is not None and i % (2 * check) == 0:
            np.savez(checkpoint, chain=sampler.get_chain(),
                     names=np.array(names), n_done=i, seed=seed,
                     acceptance=float(np.mean(sampler.acceptance_fraction)))
        if i % check or i < check:
            continue
        try:
            tau_now = float(np.max(sampler.get_autocorr_time(tol=0)))
        except Exception:
            continue
        if not np.isfinite(tau_now) or tau_now <= 0:
            continue
        tau = tau_now
        long_enough = i > 50.0 * tau
        settled = abs(tau_prev - tau) / tau < 0.01
        if long_enough and settled:
            converged_at = i
            print(f"    seed {seed}: CONVERGED at {i} iters "
                  f"(tau {tau:.0f}, {i / tau:.0f}x, d_tau "
                  f"{abs(tau_prev - tau) / tau:.4f})", flush=True)
            break
        tau_prev = tau

    # Burn-in is a fraction of what actually ran, not of the requested budget --
    # an early stop would otherwise discard the wrong slice.
    chain = sampler.get_chain()[int(burn * n_done):].reshape(-1, ndim)
    try:
        tau = float(np.max(sampler.get_autocorr_time(tol=0)))
    except Exception:
        tau = float("nan")
    return (chain, float(np.mean(sampler.acceptance_fraction)), tau,
            n_done, converged_at)

    if pool is not None:
        pool.close()
        pool.join()

def compress(chain, names, info):
    """Chain -> the four physical targets, in DESI's sigma_s8 convention.

        f_sigmar = df * f_sigmar_fid * exp(c * dm),   c = _SF_DM_COEFF
        m        = m_fid + dm                          (unit Jacobian)

    matching `_sf_fisher_reduction` (S126d). Before S126d this dropped the
    exponential, which put the chain targets in a different convention from
    DESI's Appendix A and flipped the sign of rho(f_sigmar, m) against it on
    five of six tracers (S126b).

    Note this applies the EXACT map, not the linearisation the Fisher is forced
    into: we have samples here, so `exp` can be evaluated per sample. The two
    agree to first order and the chains are the better number.
    """
    idx = {n: i for i, n in enumerate(names)}
    fsr = float(info["f_sigmar_fid"])
    dm = chain[:, idx["dm"]]
    out = {
        "qiso": chain[:, idx["qiso"]],
        "qap": chain[:, idx["qap"]],
        "f_sigmar": chain[:, idx["df"]] * fsr * np.exp(dr._SF_DM_COEFF * dm),
        "m": dm,                            # dm IS DESI's m (CHANGELOG S35)
    }
    return np.column_stack([out[p] for p in _PARAMS])


def summarize(samples, fsr_fid):
    C = np.cov(samples, rowvar=False)
    s = np.sqrt(np.diag(C))
    R = C / np.outer(s, s)
    out = {f"sigma_{p}": s[i] for i, p in enumerate(_PARAMS)}
    out["sigma_f_sigmar_frac"] = s[2] / fsr_fid
    for a in range(4):
        for b in range(a + 1, 4):
            out[f"rho_{_PARAMS[a]}_{_PARAMS[b]}"] = R[a, b]
    return out


# ---------------------------------------------------------------------------
def sweep(tracer, seeds, nwalkers, niter, burn, theory="rept", save=None,
         marg_linear=False,
          cov_override=None, pool_size=None,
          cosmo="dr1_map", moves=None, wmatrix=None, windowed_cov=False,
          allow_mixed_window=False,
          nuisance_fid=None):
    info = build(tracer, theory, cosmo=cosmo, cov_override=cov_override,
                 marg_linear=marg_linear, wmatrix=wmatrix,
                 windowed_cov=windowed_cov, nuisance_fid=nuisance_fid,
                 allow_mixed_window=allow_mixed_window)
    fsr = float(info["f_sigmar_fid"])

    cov_f, F_full, f_names = fs._sf_fisher_reduction(info, return_full=True)
    sf = np.sqrt(np.diag(cov_f))
    Rf = cov_f / np.outer(sf, sf)
    fisher = {f"sigma_{p}": sf[i] for i, p in enumerate(_PARAMS)}
    fisher["sigma_f_sigmar_frac"] = sf[2] / fsr
    for a in range(4):
        for b in range(a + 1, 4):
            fisher[f"rho_{_PARAMS[a]}_{_PARAMS[b]}"] = Rf[a, b]

    log_prob, names, fid = make_log_prob(info["likelihood"], info["params"])
    nw = nwalkers or max(2 * len(names) + 2, 32)
    # Marginalize the Fisher down to exactly the SAMPLED parameters. Under
    # --marg-linear the solved nuisances are still varied in the Fisher (see
    # the desilike warning), so this correctly integrates them out and hands
    # the sampler the 7-dim marginal rather than a 11-dim slice.
    try:
        p0_cov = fs._cov_keep_from_fisher_matrix(F_full, f_names, names)
    except Exception as exc:
        print(f"  WARNING: Fisher ball unavailable ({exc}); "
              f"falling back to hard-coded widths", flush=True)
        p0_cov = None
    print(f"\n{'=' * 72}\n  {tracer}  ({theory}, {cosmo}, {len(names)} varied, "
          f"{nw} walkers x <={niter} iters, burn {burn:.0%})\n{'=' * 72}")
    print(f"  varied: {', '.join(names)}")

    runs, diag = {}, {}
    for seed in seeds:
        ckpt = None
        if save:
            _p = Path(save)
            ckpt = _p.with_name(f"{_p.stem}_seed{seed}_partial{_p.suffix}")
        chain, acc, tau, n_ran, conv = run_emcee(
            log_prob, names, fid, seed, nw, niter, burn, checkpoint=ckpt,
            pool_size=pool_size, p0_cov=p0_cov, moves=moves)
        samp = compress(chain, names, info)
        runs[seed] = summarize(samp, fsr)
        diag[seed] = {"acceptance": acc, "tau_max": tau,
                      "n_samples": len(chain), "niter": n_ran,
                      "niter_max": niter, "converged_at": conv,
                      "converged": conv is not None, "cosmology": cosmo,
                      "nwalkers": nw, "moves": moves or "stretch",
                      "iter_per_tau": n_ran / tau if tau else np.nan}
        print(f"  seed {seed}: {len(chain)} samples, acceptance {acc:.2f}, "
              f"tau_max {tau:.1f} ({n_ran / tau:.0f} tau of chain), "
              f"{'CONVERGED' if conv else 'NOT converged'} after {n_ran} iters"
              if np.isfinite(tau) else
              f"  seed {seed}: {len(chain)} samples, acceptance {acc:.2f}")
        if save:
            # One file per seed. The loop previously wrote every seed to the
            # same path, so a sweep kept only the last chain.
            p = Path(save)
            p = p.with_name(f"{p.stem}_seed{seed}{p.suffix}")
            np.savez(p, chain=chain, names=np.array(names), samples=samp)
            print(f"    wrote {p}")
            if ckpt is not None and ckpt.exists():
                ckpt.unlink()      # the final file supersedes the checkpoint

    ref = dr.sigma_targets(tracer)
    keys = ([f"sigma_{p}" for p in ("qiso", "qap")] + ["sigma_f_sigmar_frac",
            "sigma_m"] + [f"rho_{p}" for p in _PAIRS])
    print(f"\n  {'quantity':22s} {'Fisher':>9s} {'MCMC':>9s} "
          f"{'seed rms':>9s} {'DESI':>9s} {'F/DESI':>8s} {'M/DESI':>8s}")
    for k in keys:
        vals = np.array([runs[s][k] for s in seeds])
        m, sd = vals.mean(), (vals.std() if len(vals) > 1 else 0.0)
        d = ref.get(k, np.nan)
        star = " *" if k.endswith("_m") and k.startswith("rho") else ""
        print(f"  {k:22s} {fisher[k]:9.4f} {m:9.4f} {sd:9.4f} {d:9.4f} "
              f"{fisher[k]/d:8.3f} {m/d:8.3f}{star}")
    # Stamp the convention so readers never have to guess. Files without this
    # key predate S126d and are in the old m-independent basis; comparison_plots
    # shears those on load and leaves stamped ones alone.
    return {"fisher": fisher, "mcmc": runs, "desi": ref, "diag": diag,
            "basis": "sigma_s8", "cov": info.get("cov_label", "unknown")}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracers", nargs="+", default=["LRG2"], choices=_TRACERS)
    ap.add_argument("--theory", choices=["kaiser", "rept"], default="rept")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--nwalkers", type=int, default=None)
    ap.add_argument("--max-iterations", type=int, default=4000)
    ap.add_argument("--burnin-frac", type=float, default=0.4)
    ap.add_argument("--save-chain", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--marg-linear", action="store_true",
                    help="analytically marginalise the LINEAR nuisances "
                         "(alpha0/alpha2/sn0/sn2) instead of sampling them, "
                         "cutting 11 sampled dimensions to 7 (S116)")
    ap.add_argument("--cov-file", type=Path, default=None,
                    help="npz with a 'cov' array to substitute for the "
                         "pipeline covariance (S108: the windowed one). "
                         "Explicit, and wins over --cov-at.")
    ap.add_argument("--cov-at", choices=["fiducial", "cosmology"],
                    default="fiducial",
                    help="Which cosmology the COVARIANCE is built at, "
                         "independently of --cosmology, which places the "
                         "template, the synthetic data and the derivatives. "
                         "'fiducial' (DEFAULT) is DESI's own configuration: "
                         "their sigmas come from an EZmock covariance built at "
                         "AbacusSummit c000 with only the theory at their best "
                         "fit, and they CANNOT move it -- it would mean "
                         "regenerating the mock suite. S71 tabulated this cell "
                         "and S144c measured it: it reshuffles the per-tracer "
                         "ranking by -4.9%% to +11.7%% while moving the mean "
                         "D_J by 0.1%%, so a per-tracer closure claim needs it. "
                         "'cosmology' is the old behaviour, both halves moving "
                         "together, which is nobody's configuration once "
                         "--cosmology is off the fiducial.")
    ap.add_argument("--pool", type=int, default=None,
                    help="emcee worker processes. The sampler is otherwise "
                         "SERIAL -- 32 walkers on one core while the rest idle")
    ap.add_argument("--moves", choices=["stretch", "de"], default="stretch",
                    help="emcee proposal (S118). 'de' is DEMove 0.8 + "
                         "DESnookerMove 0.2, whose step scales as "
                         "2.38/sqrt(2*ndim); 'stretch' (default) does not "
                         "scale with dimension")
    ap.add_argument("--cosmology", choices=["dr1_map", "fiducial"],
                    default="dr1_map",
                    help="Input cosmology. dr1_map (default) is DESI's "
                         "published ShapeFit-alone MAP (S70/S71); fiducial is "
                         "AbacusSummit c000, what S57/S63 ran at.")
    ap.add_argument("--windowed-cov", action="store_true",
                    help="Sample thecov's WINDOWED covariance instead of "
                         "desilike's unwindowed Gaussian+SSC. Off by "
                         "default for continuity with every pre-S135 "
                         "chain, all of which sampled the unwindowed one. "
                         "Independent of --window, which convolves the "
                         "DERIVATIVES; the thecov series wants both.")
    ap.add_argument("--nuisance-fid", default=None,
                    help="JSON of EFT nuisance fiducials, e.g. "
                         "'{\"alpha0p\": 44.6}'. S147: the emulator's inputs do "
                         "not determine these, so they sit at the desilike prior "
                         "centre by default -- a forced convention worth -45%% to "
                         "+41%% on sigma(qiso) at Fisher level. This runs a chain "
                         "somewhere else to test whether a sampled posterior is "
                         "less expansion-point-fragile than the Fisher. Reaches "
                         "the derivatives AND the covariance (core.py).")
    ap.add_argument("--desi-cov", action="store_true",
                    help="Use the DESI bundle covariance for this tracer "
                         "(paired with --window desi and the same --bundle).")
    ap.add_argument("--bundle", choices=["hod", "full"], default="full",
                    help="Which systematic bundle. 'full' = "
                         "syst-rotation-hod-photo, the three matrices §5.8 of "
                         "2411.12021 lists and the file behind DESI's published "
                         "constraints; its window carries NO nuisance templates "
                         "because those systematics sit in the covariance. "
                         "'hod' = syst-hod, smaller covariance plus 3 template "
                         "columns, kept for continuity with §123/§124/§128a.")
    ap.add_argument("--window", choices=["none", "ours", "desi"], default="ours",
                    help="Convolve the DERIVATIVES (S128a). 'ours' (DEFAULT) = "
                         "the pypower window built from the same randoms thecov "
                         "uses (window_matrix.py); 'desi' = the rotated window "
                         "shipped in the syst bundle, for pairing with that "
                         "bundle's covariance. 'none' reproduces every "
                         "pre-S128a chain, whose covariance is windowed and "
                         "whose theory is NOT -- inconsistent, and worth "
                         "30.6%% vs 16.9%% against DESI on sigma.")
    a = ap.parse_args()

    # Half a window is a CATEGORY ERROR, not a cruder approximation. A windowed
    # covariance describes the convolved band powers; bare derivatives describe
    # the unconvolved ones, so the Fisher pairs the covariance of one quantity
    # with the derivatives of another (S127g's failure mode, and why S44 calls
    # `M C_kin M^T` the WRONG OBJECT rather than a weaker one). Measured:
    #
    #   windowed cov + bare derivs    D_J 1.572   <- S149's worst corner
    #   windowed cov + convolved      D_J 0.828   <- the pair
    #   unwindowed   + bare           D_J ~1.0    <- neither
    #
    # bao/mcmc.py cannot express this: its single `--windowed` sets both halves.
    # Here they are separate flags, so refuse. There is deliberately no override:
    # a corner scan calls `sweep()` directly, which still takes `wmatrix` and
    # `windowed_cov` separately, so the diagnostic stays reachable without the
    # CLI offering a wrong configuration to anyone who has not read S149.
    if bool(a.windowed_cov) != (a.window != "none"):
        _on = "--windowed-cov" if a.windowed_cov else f"--window {a.window}"
        _off = "--window" if a.windowed_cov else "--windowed-cov"
        ap.error(
            f"{_on} without {_off} windows only ONE half, which pairs the "
            f"covariance of the convolved band powers with derivatives of the "
            f"unconvolved ones (S127g). S149 measured that corner at D_J 1.572 "
            f"against 0.828 for the pair and ~1.0 for neither -- it is worse "
            f"than not windowing at all. Pass both, or neither. There is no "
            f"flag for it: a deliberate corner scan calls sweep() directly, "
            f"which still takes wmatrix and windowed_cov separately.")

    out = {}
    import json as _json
    _nf = _json.loads(a.nuisance_fid) if a.nuisance_fid else None
    for t in a.tracers:
        # S128a: without a window the DERIVATIVES stay unconvolved while the
        # covariance is windowed, which is what every pre-S128a chain sampled.
        wm = None
        if a.window == "ours":
            from desilike_emulator.shapefit import window_matrix as wmx
            from desilike_emulator.shapefit import compare_to_desi as _ctd
            _b = _ctd.our_forecast(t, theory=a.theory, windowed=True)
            wm = wmx.load_wmatrix(t, _np_k(_b))
        elif a.window == "desi":
            from desilike_emulator.shapefit import compare_to_desi as _ctd
            wm = _ctd.rotated_window(_ctd.fs_bundle(t, a.bundle))
        cov = None
        if _nf:
            print(f"  nuisance_fid: {_nf}", flush=True)
        if a.desi_cov:
            # Covariance AND window from the SAME bundle. Taking them from
            # different variants would pair a covariance that has absorbed the
            # rotation/photo systematics with a window that still carries them
            # as templates, double-counting.
            from desilike_emulator.shapefit import compare_to_desi as _ctd
            _b = _ctd.our_forecast(t, theory=a.theory, windowed=True)
            cov = _ctd.read_desi_bundle(_ctd.fs_bundle(t, a.bundle),
                                        _b["k_edges"])["cov"]
            print(f"  {t}: DESI '{a.bundle}' bundle covariance {cov.shape}",
                  flush=True)
        if a.cov_file is not None:
            import numpy as _np
            cov = _np.load(a.cov_file)["cov"]
            print(f"  cov override from {a.cov_file}: {cov.shape}", flush=True)
        elif (a.cov_at == "fiducial" and a.cosmology != "fiducial"
              and cov is None):
            # DESI's configuration, and now the DEFAULT: template, synthetic
            # data and derivatives at --cosmology, covariance at the fiducial.
            #
            # `build` takes ONE cosmology for both halves, so the mixed cell has
            # to be assembled -- build C at the fiducial, then rebuild at the
            # sampled cosmology with that C substituted. Exactly what
            # `comparison_plots._desicfg_targets` does on the Fisher side, so
            # the two arms now match by construction instead of by remembering
            # to pass COV_DIR.
            #
            # `--desi-cov` already supplied a covariance above; that bundle is
            # DESI's own fixed matrix, which is the fiducial half by definition,
            # so this must not overwrite it -- hence `cov is None`.
            import numpy as _np
            _i = build(t, a.theory, cosmo="fiducial", wmatrix=wm,
                       windowed_cov=a.windowed_cov, nuisance_fid=_nf)
            cov = _np.array(_i["cov_components"]["C_total"], dtype=float)
            print(f"  {t}: cov built at FIDUCIAL, theory at {a.cosmology} "
                  f"(--cov-at fiducial) {cov.shape}", flush=True)
        out[t] = sweep(t, a.seeds, a.nwalkers, a.max_iterations,
                       a.burnin_frac, a.theory, a.save_chain,
                       cov_override=cov, pool_size=a.pool,
                       marg_linear=a.marg_linear,
                       cosmo=a.cosmology, moves=a.moves, wmatrix=wm,
                       windowed_cov=a.windowed_cov,
                       nuisance_fid=_nf)
    if a.json:
        import json
        ser = {t: {"fisher": v["fisher"],
                   "mcmc": {str(s): d for s, d in v["mcmc"].items()},
                   "desi": v["desi"],
                   "diag": {str(s): d for s, d in v["diag"].items()},
                   # S126d convention stamp -- readers shear files WITHOUT it.
                   "basis": v.get("basis", "sigma_s8"),
                   # S135 provenance: WHICH covariance this chain sampled.
                   # Files without it predate the stamp and, if they came from
                   # a thecov-series run, sampled the unwindowed one.
                   "cov": v.get("cov", "unknown"),
                   # S148/S144c: WHERE that covariance was built. Without it a
                   # DESI-mode chain is indistinguishable from one whose
                   # covariance followed --cosmology, and the two differ by
                   # -4.9% to +11.7% per tracer.
                   "cov_at": ("explicit" if a.cov_file is not None
                              else "desi_bundle" if a.desi_cov
                              else a.cov_at)}
               for t, v in out.items()}
        a.json.write_text(json.dumps(ser, indent=2, default=float))
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
