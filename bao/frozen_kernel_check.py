#!/usr/bin/env python
"""Score the FROZEN fiducial kernels against kernels built at the sampled Omega_m.

WHAT THIS ANSWERS
-----------------
The windowed fourier covariance is assembled from thecov survey kernels that are
frozen on disk at the DESI fiducial. Cosmology reaches it only through P(k). So
a design point away from the fiducial gets a covariance whose GEOMETRY belongs
to a different universe, and nothing in the pipeline knows by how much.

S102 does not answer this. It compared three CONFIGURATIONS that all used the
same frozen kernels, and measured the cost of partial frame-fixing (0.4-0.6%).
Whether the frozen kernels are an adequate substitute for kernels actually built
at that cosmology is a different question, and needs kernels built there.

THE THREE ARMS
--------------
Per (tracer, Omega_m), from ONE theory evaluation each, with everything except
the kernels held identical:

    frozen        fiducial kernels, cosmo=None            <- production today
    frozen+full   fiducial kernels, cosmo=<sampled>       <- both corrections on
    true          true_omega_m=<Om>, AND cosmo=<sampled>  <- ground truth

THE THIRD LINE IS THE TRAP (S145c). `thecov_kernels --omega-m` moves the
randoms' POSITIONS and nothing else: `nz_raw = (1/WEIGHT_FKP - 1)/fkp_p0` is a
comoving density in DESI's FIDUCIAL frame and the cosmology argument never
touches it. So the true arm needs `cosmo=` as well, or it differs from the
frozen arms in DENSITY as well as geometry when only geometry is meant to vary.
Omitting it inflated every number in S145a/S145b by 2-5x and produced a
spurious 7x degradation on QSO. It survived two changelog sections because it
scales with how much the density term matters -- a plausible-looking inflation
on the cosmic-variance-dominated tracer, absurd only on the shot-noise-dominated
one.

WHAT IS REPORTED, AND WHY SEPARATELY
------------------------------------
D_J (Jeffreys divergence) against the true arm is the summary, but sigma, the
covariance diagonal and rho are reported alongside because they DISAGREE: the
Fisher compression is about twice as forgiving as the covariance it is built
from, so a sigma-only summary understates the error. S145b found the frozen
kernels excellent for orientation (|drho| ~ 0.005) and mediocre for scale.

Usage (from bao/, emulator env):
    python frozen_kernel_check.py --tracers LRG2 --omega-m 0.20 0.50
    python frozen_kernel_check.py --self-test
    python frozen_kernel_check.py --list          # what kernels exist
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import contextlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tracer_forecast_emulator.bao import core  # noqa: E402  (before h5py-importing modules)
import numpy as np               # noqa: E402
from tracer_forecast_emulator.bao import fourier_space as fs  # noqa: E402
from tracer_forecast_emulator.bao import windowed_cov as wc  # noqa: E402
from util import (get_tracer_config, tracer_area, ntracers,  # noqa: E402
                  jeffreys,
                  thecov_kernel_path)

TRACERS = ["BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO"]
KMAX_COV = core.LABEL_KMAX_COV
KERNEL_KMIN = 0.01


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
# `jeffreys` is util's -- one implementation for both grids and both plotters.
# It RAISES on a singular input, which is what a validation harness wants: a
# NaN here would be scored as "no disagreement".


def _rho(targets) -> float:
    d = targets["cov_DH_over_rd_DH_over_rd"] * targets["cov_DM_over_rd_DM_over_rd"]
    return float(targets["cov_DH_over_rd_DM_over_rd"] / np.sqrt(d)) if d > 0 else np.nan


# ---------------------------------------------------------------------------
# the arms
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _spy(extra):
    """Run `windowed_gaussian_cov` with `extra` merged into its kwargs, and keep
    what went in and what came out.

    Intercepting the REAL call rather than reconstructing `pk_ext` here is
    deliberate: the plan's S5.2 asks for byte-identical theory input across
    arms, and rebuilding it would be a second implementation that could drift
    from the one production uses. `_captured["pk"]` is then compared across
    arms, which is what would catch an arm differing in something unintended --
    the S145c failure mode, and the same check that found `W` was a rebinning
    matrix in S106.
    """
    orig = wc.windowed_gaussian_cov
    cap = {}

    def patched(tracer_bin, pk_ext, ells, **kw):
        cap["pk"] = np.array(pk_ext, dtype=np.float64, copy=True)
        cap["kw"] = dict(kw)
        cap["ells"] = tuple(int(l) for l in ells)
        C = orig(tracer_bin, pk_ext, ells, **{**kw, **extra})
        cap["C"] = np.asarray(C, dtype=np.float64)
        return C

    wc.windowed_gaussian_cov = patched
    try:
        yield cap
    finally:
        wc.windowed_gaussian_cov = orig


def _target_cov(targets, apmode):
    """The TARGET covariance -- what the emulator's labels actually are.

    D_J belongs on this as well as on the data covariance, and it is the better
    summary of the two: max|sigma-1| drops rho entirely, while the 2x2 folds
    sigma_DH, sigma_DM and their correlation into one number. The data-covariance
    D_J answers "is this the same covariance"; this one answers "does it give the
    same forecast", and only the second is what the labels carry.

    qiso is rank-1 in (DH, DM) BY CONSTRUCTION -- one dilation scales both, so
    J = [DH; DM] is a column vector and the physical 2x2 is singular. Those bins
    use the 1x1 in sigma_DV, where D_J reduces to 0.5*(r - 1/r)^2 for a ratio r.
    """
    if apmode == "qiso":
        sv = _cov_to_sigma_triplet_dv(targets)
        return np.array([[sv ** 2]])
    return np.array(
        [[targets["cov_DH_over_rd_DH_over_rd"], targets["cov_DH_over_rd_DM_over_rd"]],
         [targets["cov_DH_over_rd_DM_over_rd"], targets["cov_DM_over_rd_DM_over_rd"]]],
        dtype=np.float64)


def _cov_to_sigma_triplet_dv(targets):
    return float(np.asarray(fs._cov_to_sigma_triplet(targets))[2])


def _w0wa(w0, wa):
    """The sample's dark-energy entries: empty for flat LCDM."""
    return {} if w0 is None else {"w0": float(w0), "wa": float(wa)}


def run_arm(tracer, om, extra, *, n_factor=1.0, cap_out=None, w0=None, wa=None):
    """One arm: returns (data cov, sigma triplet, rho, pk_ext, target cov).

    `cap_out`, if given, is updated with the raw spy capture -- `ells` in
    particular, which the caller cannot otherwise recover: the fitted
    multipoles come from `observable.ells` and so vary by tracer (a qiso bin
    fits the monopole alone). Additive, so existing callers are untouched.
    """
    cfg = get_tracer_config(tracer, data_release="dr1")
    apmode = ("qiso" if core.is_iso_tracer_bin(tracer, "dr1") else "qparqper")
    wm = wc.bao_fit_wmatrix(tracer, kmax=KMAX_COV, apmode=apmode)
    sample = {**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY, "Om": float(om),
              **_w0wa(w0, wa),
              "N_tracers": float(ntracers(tracer, "dr1")) * float(n_factor)}
    with _spy(extra) as cap:
        targets = fs.run_fisher(
            sample, tracer_bin=tracer, zrange=cfg["zrange"],
            z_eff=float(cfg["z_eff"]), area=tracer_area(tracer, "dr1"),
            windowed_cov=True, wmatrix=wm, kmax_cov=KMAX_COV,
        )
    if cap_out is not None:
        cap_out.update(cap)
    if "C" not in cap:
        raise RuntimeError(f"{tracer}: windowed_gaussian_cov was never called -- "
                           f"the windowed path did not run")
    return (cap["C"], np.asarray(fs._cov_to_sigma_triplet(targets)),
            _rho(targets), cap["pk"], _target_cov(targets, apmode))


def compare(tracer, om, n_factor=1.0, w0=None, wa=None):
    """frozen / frozen+full / true at one (tracer, Omega_m[, w0, wa])."""
    theta, _ = core._to_bao_cosmo_params(
        {**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY, "Om": float(om),
         **_w0wa(w0, wa)})
    # The one cosmology for the sample, the true kernel's file AND its J(z):
    # the true arm's density correction comes from `cosmo`, so a w0wa kernel
    # scored with a flat-LCDM `cosmo` would repeat S145c in the w0wa direction.
    cosmo = core.get_cosmo(("DESI", dict(theta)))

    arms = {
        "frozen":      dict(cosmo=None),
        "frozen+full": dict(cosmo=cosmo),
        "true":        dict(cosmo=cosmo, true_omega_m=float(om),
                            **({} if w0 is None else
                               dict(true_w0=float(w0), true_wa=float(wa)))),
    }
    out = {}
    for name, extra in arms.items():
        C, sig, rho, pk, Ct = run_arm(tracer, om, extra, n_factor=n_factor,
                                      w0=w0, wa=wa)
        out[name] = dict(C=C, sigma=sig, rho=rho, pk=pk, Ctgt=Ct)

    # The theory must be identical across arms; only the kernels may differ.
    ref = out["frozen"]["pk"]
    for name in ("frozen+full", "true"):
        d = np.max(np.abs(out[name]["pk"] - ref))
        if d > 0:
            raise RuntimeError(
                f"{tracer} Om={om}: theory input differs between 'frozen' and "
                f"'{name}' by {d:.3e}. The arms would then differ in the THEORY "
                f"as well as the kernels, which is the S145c failure mode.")

    # And the covariances must NOT be identical: a silent no-op would score the
    # approximation against itself and report zero error (S106 found exactly
    # that, for `W`).
    for a, b in (("frozen", "frozen+full"), ("frozen", "true")):
        r = (np.linalg.norm(out[a]["C"] - out[b]["C"])
             / max(np.linalg.norm(out[a]["C"]), 1e-300))
        out[f"d({a},{b})"] = float(r)
        if r == 0.0:
            raise RuntimeError(
                f"{tracer} Om={om}: '{a}' and '{b}' covariances are IDENTICAL. "
                f"Either the argument did not reach thecov, or the true kernel "
                f"resolved to the fiducial file. Both would report zero error.")
    return out


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def _report(tracer, om, res):
    Ct = res["true"]["C"]
    st, rt = res["true"]["sigma"], res["true"]["rho"]
    print(f"\n{tracer}  Omega_m = {om:.4f}   "
          f"(||dC||/||C||: frozen->full {res['d(frozen,frozen+full)']:.4f}, "
          f"frozen->true {res['d(frozen,true)']:.4f})")
    # rho is reported as its VALUE and as a ratio, not only as drho: rho is an
    # emulator target in its own right for the anisotropic bins, and drho alone
    # gives no scale to judge it against (these sit near -0.4, so a 0.008 shift
    # is ~2%, not the ~1% a reader might assume from the number's size).
    print(f"  true rho = {rt:+.5f}" if np.isfinite(rt) else "  true rho = n/a (qiso)")
    print(f"  {'arm':<13}{'D_J data':>10}{'D_J tgt':>10}{'max|sig-1|':>12}"
          f"{'diag/true':>11}{'sig ratios (DH, DM, DV)':>32}"
          f"{'rho':>10}{'rho/true-1':>12}")
    for name in ("frozen", "frozen+full"):
        C, s, r = res[name]["C"], res[name]["sigma"], res[name]["rho"]
        dj = jeffreys(C, Ct)
        # NO D_J -> sigma conversion. `sqrt(D_J/2)` was reported here and was
        # wrong by 20-100x: D_J ~ 2e^2 holds for a fractional error e that is
        # UNIFORM across eigendirections, and this one is not remotely. The
        # frozen kernels differ from the true ones mostly in weak directions
        # that the Fisher never samples -- measured on LRG1 at Omega_m 0.5,
        # D_J 5.09 against sigma ratios of 0.957-0.984. So D_J is reported as
        # itself, and the sigma error is MEASURED alongside it rather than
        # inferred from it. They answer different questions and disagree by
        # orders of magnitude; that disagreement is the result, not noise.
        err = max(abs(a / b - 1.0) for a, b in zip(s, st)
                  if np.isfinite(b) and b > 0)
        diag = float(np.median(np.sqrt(np.diag(C) / np.diag(Ct))))
        ratios = "  ".join(f"{a/b:.4f}" if np.isfinite(b) and b > 0 else "  --  "
                           for a, b in zip(s, st))
        drho = (r - rt) if np.isfinite(r) and np.isfinite(rt) else np.nan
        djt = jeffreys(res[name]["Ctgt"], res["true"]["Ctgt"])
        rr = (r / rt - 1.0) if (np.isfinite(r) and np.isfinite(rt) and rt != 0
                                ) else np.nan
        print(f"  {name:<13}{dj:>10.4f}{djt:>10.5f}{err:>11.2%}{diag:>11.4f}"
              f"{ratios:>32}{r:>10.4f}{rr:>11.2%}")


def _self_test(tracer):
    """Score the plumbing without needing an off-fiducial kernel.

    Runs the frozen arm TWICE and requires D_J exactly 0 and byte-identical
    sigma. That validates the scoring, the interception and the determinism of
    the theory evaluation. It does NOT exercise off-fiducial kernel resolution,
    which needs a file that only NERSC can produce -- `compare` asserts on that
    path instead, by refusing identical covariances.
    """
    print(f"self-test on {tracer}: frozen arm twice, expecting an exact null")
    C1, s1, r1, pk1, _t1 = run_arm(tracer, core.FID_COSMOLOGY["Om"], dict(cosmo=None))
    C2, s2, r2, pk2, _t2 = run_arm(tracer, core.FID_COSMOLOGY["Om"], dict(cosmo=None))
    dj = jeffreys(C1, C2)
    # NOT `dj == 0`. With A bit-identical to B, D_J is still
    # tr(B^-1 A) + tr(A^-1 B) - 2k evaluated in floating point: two traces of
    # ~k against an exact 2k, so the floor is k * eps * cond, measured at 1e-14
    # here. The real null is that the INPUTS are identical, which is checked
    # exactly below; D_J only has to sit at that floor. For scale, a 0.1%
    # covariance error gives D_J ~ 2e-6, so 1e-8 separates them by orders.
    ok = (abs(dj) < 1e-8 and np.array_equal(s1, s2) and np.array_equal(pk1, pk2)
          and np.array_equal(C1, C2))
    print(f"  D_J            {dj:.3e}   (roundoff floor; want < 1e-8)")
    print(f"  sigma equal    {np.array_equal(s1, s2)}")
    print(f"  theory equal   {np.array_equal(pk1, pk2)}")
    print(f"  cov equal      {np.array_equal(C1, C2)}")
    print("  PASS" if ok else "  FAIL")
    return 0 if ok else 1


def _list_kernels(oms, w0=None, wa=None):
    print(f"{'tracer':<11}{'fiducial':>10}" + "".join(f"{f'Om={o:g}':>10}" for o in oms))
    for t in TRACERS:
        row = f"{t:<11}"
        p = thecov_kernel_path(t, 1.0, KERNEL_KMIN, "bao", KMAX_COV)
        row += f"{'yes' if p.exists() else '-':>10}"
        for o in oms:
            q = thecov_kernel_path(t, 1.0, KERNEL_KMIN, "bao", KMAX_COV, omega_m=o,
                                   w0=w0, wa=wa)
            row += f"{'yes' if q.exists() else '-':>10}"
        print(row)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracers", nargs="+", default=["LRG2"], choices=TRACERS)
    ap.add_argument("--omega-m", nargs="+", type=float, default=[0.20, 0.50])
    ap.add_argument("--w0", type=float, default=None,
                    help="CPL w0 applied at every --omega-m (flat w0waCDM "
                         "kernels); needs --wa")
    ap.add_argument("--wa", type=float, default=None)
    ap.add_argument("--n-factor", type=float, default=1.0,
                    help="density relative to DR1. The cosmology axis is what "
                         "this measures, so the default holds N fixed; vary it "
                         "only to check the two axes do not interact.")
    ap.add_argument("--self-test", action="store_true",
                    help="validate the scoring and interception, no off-fiducial "
                         "kernel needed")
    ap.add_argument("--list", action="store_true",
                    help="which kernels are on disk")
    args = ap.parse_args()
    if (args.w0 is None) != (args.wa is None):
        ap.error("--w0 and --wa go together")

    if args.list:
        _list_kernels(args.omega_m, args.w0, args.wa)
        return 0
    if args.self_test:
        return _self_test(args.tracers[0])

    rc = 0
    for t in args.tracers:
        for om in args.omega_m:
            p = thecov_kernel_path(t, 1.0, KERNEL_KMIN, "bao", KMAX_COV,
                                   omega_m=om, w0=args.w0, wa=args.wa)
            if not p.exists():
                print(f"\n{t} Omega_m={om:.4f}: no true kernel ({p.name}) -- "
                      f"skipping. Build it with scripts/joblist_bao_om.tsv.")
                rc = max(rc, 2)
                continue
            _report(t, om, compare(t, om, n_factor=args.n_factor,
                                   w0=args.w0, wa=args.wa))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
