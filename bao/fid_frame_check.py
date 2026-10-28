#!/usr/bin/env python
"""Score a FIDUCIAL-FRAME windowed Fisher against kernels built at the sampled Omega_m.

WHAT THIS ANSWERS
-----------------
The labels mix frames: the thecov kernels are DESI-fiducial geometry (randoms
placed with fiducial distances) while P(k) is in theta's own comoving coordinates
(template at theta, q = 1). `frozen_kernel_check` measures what that costs against
kernels rebuilt at theta (§111: 1-13% in sigma). Rebuilding kernels at every
cosmology is not affordable; `thecov_kernels` builds references at a flat-LCDM
Omega_m or a flat w0waCDM (Omega_m, w0, wa), not at Omega_k.

The other consistent frame is DESI's own: everything in fiducial coordinates.
There the frozen kernels are exact -- the observed survey laid out with fiducial
distances IS the fiducial-kernel geometry, and the catalogue density is natively
fiducial-frame, so no J(z) is needed. theta enters through its clustering seen in
fiducial coordinates, q' = D_theta / D_fid at z_eff, for Omega_k and w0/wa as for
Omega_m. This script asks whether that reproduces the rebuilt kernels (§135).

THE ARMS
--------
Per (tracer, Omega_m), at the tracer's tracers.yaml z_eff and DR1 N, all through
the production likelihood (b1, dbeta, Sigmas, pcs broadband varied; DESI's window
matrix on the mean):

    production  fiducial kernels, P in theta coords, wiggle-only model  <- labels
    true        kernels built at Omega_m (+ J(z) density), theta coords <- reference
    fid         fiducial kernels; the covariance's theory FULLY AP-mapped
                by q' (amplitude 1/(qpar qper^2), broadband, wiggles); the
                signal scaled by the same Jacobian (C / jac^2); derivatives
                at q'; sigma(D)/D = sigma_q / q'

`--model move-all` (the default) gives the `true` and `fid` arms desilike's
'fog-damping move-all' model. desilike's BAO models compute the AP Jacobian and
never apply it, and without 'move-all' evaluate the smooth spectrum at the
OBSERVED k while the wiggles move. At q = 1 that is invisible; at q' != 1 it
rescales the BAO signal by ~q'^-1.5 and the frames disagree by 10-20% (§135).
`production` keeps the label model whatever `--model` says, and is scored against
a `true` arm with that same model.

Two fid-arm ranges: `B` keeps the full k_obs grid (DESI's convention: the cut is
in fiducial units, so the physical range moves with q'); `matched` keeps the
k_obs bins whose TRUE k matches the true arm's selection (by q'_iso, so only
approximately for an anisotropic map).

The Fisher is built by hand -- J^T C^-1 J over the selected bins plus the Gaussian
prior precision, J by central differences through the likelihood (the pipeline
root, §127) with every varied parameter pinned -- so the k-range can be cut by
bin selection. `--null` checks it against desilike's Fisher at the fiducial.

Not exact even in principle: one dilation per shell (q' at z_eff), and the `true`
arm still carries DESI's fiducial-frame window MATRIX on its mean, so it is the
best reference on disk, not a perfect one.

Usage (from bao/, emulator env):
    python fid_frame_check.py --null --tracers LRG2 BGS
    python fid_frame_check.py --tracers LRG2 BGS --omega-m 0.20 0.50
    python fid_frame_check.py --tracers BGS --point 0.2088 -2.2418 1.7052
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import contextlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tracer_forecast_emulator.bao import core  # noqa: E402
import numpy as np  # noqa: E402
from tracer_forecast_emulator.bao import fourier_space as fs  # noqa: E402
from tracer_forecast_emulator.bao import config_space as cs  # noqa: E402
from tracer_forecast_emulator.bao import windowed_cov as wc  # noqa: E402
from tracer_forecast_emulator.bao import frozen_kernel_check as fkc  # noqa: E402
from tracer_forecast_emulator.util import (get_tracer_config, tracer_area,  # noqa: E402
                                           ntracers, thecov_kernel_path)

KMAX = fkc.KMAX_COV
DK = 0.005
FIT_KMIN = 0.02


# ---------------------------------------------------------------------------
# the remap
# ---------------------------------------------------------------------------
def _remap(theta, z_eff, apmode):
    """q' = D_theta / D_fid at z_eff, as desilike's template computes D_H, D_M."""
    ct = core.get_cosmo(("DESI", dict(theta)))
    cf = fs._fid_cosmology()["cosmo"]
    dh = float(cf.efunc(z_eff) / ct.efunc(z_eff))
    dm = float(ct.comoving_angular_distance(z_eff) / cf.comoving_angular_distance(z_eff))
    return ct, cs._q_params(apmode, dh, dm)


def ap_remap_poles(k, poles, qpar, qper, nmu=64):
    """P_0,2,4 in theta's coordinates -> the same field seen in fiducial coordinates.

    The FULL AP map, P_obs(k, mu) = P(k', mu') / (qpar qper^2) with k', mu' from
    desilike's own `ap_k_mu`. `cov_params` cannot do this: it evaluates the BAO
    model at q', which moves the wiggles and nothing else (§135), so the
    covariance's cosmic-variance/shot-noise balance came out wrong by the
    Jacobian.

    Linear extrapolation in k beyond the kernel grid's ends: k' leaves it by up to
    ~1/q' (0.30 -> 0.35 at Omega_m 0.5), so the top fit bins rest on it.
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


@contextlib.contextmanager
def _model(name):
    """Build every BAO theory with `name` as its desilike model string."""
    if name == "fog-damping":
        yield
        return
    orig = core.DampedBAOWigglesTracerPowerSpectrumMultipoles

    def patched(*a, **kw):
        kw["model"] = name
        return orig(*a, **kw)

    core.DampedBAOWigglesTracerPowerSpectrumMultipoles = patched
    try:
        yield
    finally:
        core.DampedBAOWigglesTracerPowerSpectrumMultipoles = orig


# ---------------------------------------------------------------------------
# the arms
# ---------------------------------------------------------------------------
def _setup(tracer, om, w0=None, wa=None):
    cfg = get_tracer_config(tracer, data_release="dr1")
    apmode = "qiso" if core.is_iso_tracer_bin(tracer, "dr1") else "qparqper"
    wm = wc.bao_fit_wmatrix(tracer, kmax=KMAX, apmode=apmode)
    sample = {**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY, "Om": float(om),
              **fkc._w0wa(w0, wa), "N_tracers": float(ntracers(tracer, "dr1"))}
    theta, hrdrag = core._to_bao_cosmo_params(sample)
    build = dict(tracer_bin=tracer, zrange=cfg["zrange"], z_eff=float(cfg["z_eff"]),
                 area=tracer_area(tracer, "dr1"), data_release="dr1",
                 windowed_cov=True, wmatrix=wm, kmax_cov=KMAX)
    return apmode, sample, theta, hrdrag, build


def _unit_q(apmode):
    return {"qiso": 1.0} if apmode == "qiso" else {"qpar": 1.0, "qper": 1.0}


def _is_fiducial(om, w0=None, wa=None):
    return (abs(om - core.FID_COSMOLOGY["Om"]) < 1e-9
            and (w0 is None or (w0 == -1.0 and wa == 0.0)))


def production_info(tracer, om, w0=None, wa=None):
    apmode, sample, theta, hrdrag, build = _setup(tracer, om, w0, wa)
    info = fs._build_prod_info(sample["N_tracers"], theta, hrdrag, **build)
    return info, _unit_q(apmode)


def true_info(tracer, om, model, w0=None, wa=None):
    apmode, sample, theta, hrdrag, build = _setup(tracer, om, w0, wa)
    # `cosmo` is theta's full cosmology, w0/wa included, so the J(z) that puts
    # the catalogue density in the kernel's frame is the kernel's own (S145c).
    extra = ({} if _is_fiducial(om, w0, wa) else
             dict(cosmo=core.get_cosmo(("DESI", dict(theta))), true_omega_m=float(om),
                  **({} if w0 is None else dict(true_w0=float(w0), true_wa=float(wa)))))
    with _model(model), fkc._spy(extra):
        info = fs._build_prod_info(sample["N_tracers"], theta, hrdrag, **build)
    return info, _unit_q(apmode)


def fid_info(tracer, om, model, w0=None, wa=None):
    """Returns (info, q', anisotropic q'). The covariance's remap is anisotropic
    even for a qiso fit: the field is."""
    apmode, sample, theta, hrdrag, build = _setup(tracer, om, w0, wa)
    z_eff = build["z_eff"]
    cosmo_t, remap = _remap(theta, z_eff, apmode)
    _, aniso = _remap(theta, z_eff, "qparqper")
    orig = wc.windowed_gaussian_cov

    def patched(tracer_bin, pk_ext, ells, **kw):
        k_ext = np.arange(kw["kernel_kmin"] + kw["dk"] / 2.0, kw["kmax"], kw["dk"])
        return orig(tracer_bin, ap_remap_poles(k_ext, pk_ext, aniso["qpar"], aniso["qper"]),
                    ells, **kw)

    with _model(model):
        wc.windowed_gaussian_cov = patched
        try:
            info = fs._build_prod_info(sample["N_tracers"], theta, hrdrag,
                                       cosmo=cosmo_t, **build)
        finally:
            wc.windowed_gaussian_cov = orig
        C = np.asarray(info["cov_components"]["C_total"], dtype=np.float64)
        # The true mean is jac * (theta's model, remapped), so every derivative
        # carries jac: F = (jac J)^T C^-1 (jac J) = J^T (C / jac^2)^-1 J. Scaling
        # the covariance rather than b1/dbeta also works for qiso bins, where dbeta
        # is fixed. Priors are in parameter space and stay put.
        jac = 1.0 / (aniso["qpar"] * aniso["qper"] ** 2)
        info = fs._build_prod_info(sample["N_tracers"], theta, hrdrag, cosmo=cosmo_t,
                                   cov_override=C / jac ** 2, **build)
    return info, remap, aniso


# ---------------------------------------------------------------------------
# the Fisher
# ---------------------------------------------------------------------------
def manual_fisher(info, qpoint, sel=None):
    """Marginal covariance of the q's over the bins `sel` (all when None)."""
    like, obs = info["likelihood"], info["observable"]
    varied = list(like.varied_params)
    names = [str(p) for p in varied]
    p0 = {str(p): float(p.value) for p in varied}
    p0.update({k: v for k, v in info["params"].items() if k in p0})
    p0.update(qpoint)

    def model_vec(p):
        like(**p)
        return np.array(obs.flattheory, dtype=np.float64)

    m0 = model_vec(p0)
    J = np.empty((m0.size, len(names)))
    for i, n in enumerate(names):
        h = 1e-4 * max(abs(p0[n]), 1.0)
        J[:, i] = (model_vec({**p0, n: p0[n] + h}) - model_vec({**p0, n: p0[n] - h})) / (2 * h)
    model_vec(p0)
    C = np.asarray(like.covariance, dtype=np.float64)
    sel = np.ones(m0.size, bool) if sel is None else sel
    Js, Cs = J[sel], C[np.ix_(sel, sel)]
    F = Js.T @ np.linalg.solve(Cs, Js)
    for i, p in enumerate(varied):
        if getattr(p.prior, "dist", None) == "norm":
            F[i, i] += 1.0 / float(p.prior.scale) ** 2
    return fs._cov_q_from_fisher_matrix(F, names, bao_internal=list(qpoint))


def frac_sigma(covq, qpoint):
    """sigma(D)/D per q, and rho when anisotropic. At q' the model is a universe with
    distances q * D_fid, so sigma(D)/D = sigma_q / q'."""
    s = np.sqrt(np.diag(covq)) / np.array(list(qpoint.values()))
    rho = covq[0, 1] / np.sqrt(covq[0, 0] * covq[1, 1]) if len(qpoint) == 2 else np.nan
    return s, rho


def _kgrid(n):
    k = np.arange(FIT_KMIN + DK / 2.0, KMAX, DK)
    if n % k.size:
        raise RuntimeError(f"data vector of {n} is not a whole number of {k.size}-bin "
                           f"multipoles; the fit grid is not what this assumes")
    return np.concatenate([k] * (n // k.size))


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def _fmt(s, ref, rho, rho_ref):
    r = "  ".join(f"{a / b:.4f}" for a, b in zip(s, ref))
    if np.isfinite(rho_ref):
        r += f"   rho {rho:+.4f} (true {rho_ref:+.4f})"
    return r


def compare(tracer, om, model, w0=None, wa=None):
    ip, qp = production_info(tracer, om, w0, wa)
    it0, qt = true_info(tracer, om, "fog-damping", w0, wa)
    s_p, r_p = frac_sigma(manual_fisher(ip, qp), qp)
    s_t0, r_t0 = frac_sigma(manual_fisher(it0, qt), qt)
    it, _ = ((it0, qt) if model == "fog-damping"
             else true_info(tracer, om, model, w0, wa))
    iff, qf, aniso = fid_info(tracer, om, model, w0, wa)

    n = np.asarray(it["cov_components"]["C_total"]).shape[0]
    kk = _kgrid(n)
    qiso = aniso["qpar"] ** (1 / 3) * aniso["qper"] ** (2 / 3)
    if qiso < 1:
        a, b = FIT_KMIN, 0.3 * qiso - 0.004
    else:
        a, b = FIT_KMIN * qiso + 0.004, 0.3 - 0.004
    sel_f = (kk >= a) & (kk <= b)
    sel_t = (kk >= a / qiso) & (kk <= b / qiso)

    s_t, r_t = frac_sigma(manual_fisher(it, qt), qt)
    s_B, r_B = frac_sigma(manual_fisher(iff, qf), qf)
    s_tm, r_tm = frac_sigma(manual_fisher(it, qt, sel_t), qt)
    s_fm, r_fm = frac_sigma(manual_fisher(iff, qf, sel_f), qf)

    print(f"\n{tracer}  {_label(om, w0, wa)}   q' = ({aniso['qpar']:.4f}, {aniso['qper']:.4f})"
          f"   fid model: {model}")
    print(f"  true sigma(D)/D = {'  '.join(f'{x:.5g}' for x in s_t)}")
    print(f"  {'production':<22}{_fmt(s_p, s_t0, r_p, r_t0)}")
    print(f"  {'fid, B (full k_obs)':<22}{_fmt(s_B, s_t, r_B, r_t)}")
    print(f"  {'fid, matched true k':<22}{_fmt(s_fm, s_tm, r_fm, r_tm)}"
          f"   [{sel_f.sum()} vs {sel_t.sum()} bins]")
    err = lambda s, ref: float(np.max(np.abs(np.asarray(s) / np.asarray(ref) - 1.0)))
    return dict(production=err(s_p, s_t0), B=err(s_B, s_t), matched=err(s_fm, s_tm),
                qpar=aniso["qpar"], qper=aniso["qper"], sigma_true=s_t)


def _label(om, w0=None, wa=None):
    if w0 is None:
        return f"Omega_m = {om:.2f}"
    return f"Omega_m = {om:.4f}, w0 = {w0:.4f}, wa = {wa:.4f}"


def null_test(tracer, model):
    """At the fiducial: the hand-built Fisher equals desilike's, and q' = 1 makes
    the fid arm the true arm exactly."""
    om = core.FID_COSMOLOGY["Om"]
    ip, qp = production_info(tracer, om)
    mine = np.sqrt(np.diag(manual_fisher(ip, qp)))
    ref = np.sqrt(np.diag(np.linalg.inv(fs._q_fisher_from_bao_likelihood_info(ip))))
    it, qt = true_info(tracer, om, model)
    iff, qf, _ = fid_info(tracer, om, model)
    s_t, _ = frac_sigma(manual_fisher(it, qt), qt)
    s_f, _ = frac_sigma(manual_fisher(iff, qf), qf)
    d1 = float(np.max(np.abs(mine / ref - 1.0)))
    d2 = float(np.max(np.abs(s_f / s_t - 1.0)))
    print(f"{tracer} null: manual/desilike Fisher {d1:.1e}   fid/true at fiducial {d2:.1e}")
    return max(d1, d2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracers", nargs="+", default=["LRG2", "BGS"], choices=fkc.TRACERS)
    ap.add_argument("--omega-m", nargs="+", type=float, default=None,
                    help="flat-LCDM points (default 0.20 0.50 unless --point)")
    ap.add_argument("--point", nargs=3, type=float, action="append", default=[],
                    metavar=("OM", "W0", "WA"),
                    help="a flat w0waCDM point; repeatable. Scored against "
                         "kernels built with thecov_kernels --omega-m --w0 --wa")
    ap.add_argument("--model", default="fog-damping move-all",
                    choices=["fog-damping move-all", "fog-damping"],
                    help="desilike model string for the true and fid arms")
    ap.add_argument("--null", action="store_true")
    args = ap.parse_args()

    if args.null:
        worst = max(null_test(t, args.model) for t in args.tracers)
        return 0 if worst < 1e-5 else 1

    oms = args.omega_m if args.omega_m is not None else ([] if args.point else [0.20, 0.50])
    points = [(om, None, None) for om in oms] + [tuple(p) for p in args.point]
    rows = []
    for t in args.tracers:
        for om, w0, wa in points:
            p = thecov_kernel_path(t, 1.0, fkc.KERNEL_KMIN, "bao", KMAX, omega_m=om,
                                   w0=w0, wa=wa)
            if not p.exists():
                print(f"\n{t} {_label(om, w0, wa)}: no true kernel ({p.name}), skipped")
                continue
            try:
                rows.append((t, om, w0, wa, compare(t, om, args.model, w0, wa)))
            except RuntimeError as e:   # partial kernel checkpoints raise here
                print(f"\n{t} {_label(om, w0, wa)}: skipped -- {e}")

    print("\nSUMMARY  max|sigma/true - 1|")
    print(f"  {'tracer':<11}{'Om':>7}{'w0':>8}{'wa':>8}{'qpar':>8}{'qper':>8}"
          f"{'production':>12}{'fid B':>10}{'matched':>10}")
    for t, om, w0, wa, r in rows:
        w0s, was = ("--", "--") if w0 is None else (f"{w0:.3f}", f"{wa:.3f}")
        print(f"  {t:<11}{om:>7.4f}{w0s:>8}{was:>8}{r['qpar']:>8.4f}{r['qper']:>8.4f}"
              f"{r['production']:>12.2%}{r['B']:>10.2%}{r['matched']:>10.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
