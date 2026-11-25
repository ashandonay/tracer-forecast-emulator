#!/usr/bin/env python
"""Score the FROZEN fiducial kernels against kernels built at the sampled Omega_m.

The shapefit twin of `bao/frozen_kernel_check.py`: the reproducible harness for
the shapefit cosmology axis.

DATA vs TARGET COVARIANCE
-------------------------
The DATA covariance is the 72x72 thecov matrix on the fit grid. Scoring it
answers "is this the same covariance". The emulator does not carry a covariance,
it carries ten numbers -- four sigmas and six correlations of (q_iso, q_ap,
f_sigmar, m) -- so the question the LABELS pose is "does it give the same
forecast", and that is a D_J on the 4x4 those ten numbers reconstruct.

The two can DISAGREE IN SIGN. On the BAO grid at LRG2, `frozen+full` improves
the data covariance (D_J 4.715 -> 3.440) and degrades the target covariance
(0.00059 -> 0.01335) at the same design point, because the frozen-kernel error
sits almost entirely in weak
directions the Fisher never samples, so a data-covariance summary is scoring
directions the labels never see.

Both columns are printed.

THE ARMS
--------
Per (tracer, Omega_m), from ONE theory evaluation each, everything except the
kernels held identical:

    frozen        fiducial kernels, cosmo=None            <- theta-coordinate labels
    frozen+full   fiducial kernels, cosmo=<sampled>       <- both corrections on
    true          true_omega_m=<Om>, AND cosmo=<sampled>  <- ground truth
    fidcoords     fiducial kernels, cosmo=None, the forecast in DESI's fiducial
                  coordinates (core.COORDS)               <- the `covar` labels

All arms emit the same targets (the mean labels' quantities), so `fidcoords`
against `true` measures the coordinates, not the convention. Its theory input
is theta's field in fiducial coordinates, so it is exempt from the
identical-theory check; in those coordinates the frozen kernels ARE the
survey's geometry and the catalog density is native, so it takes no `cosmo=`.

`fidcoords` and `true` are not the same measurement: the fit range
[0.02, 0.2] in fiducial k is [0.02/q', 0.2/q'] in theta's k, anisotropically
(q'_par != q'_per). For full shape sigma depends strongly on kmax, so their
difference is mostly that range, not an error in either. Matching the range
(isotropically, by q'_iso) removes most of it where |q' - 1| is small; the
anisotropic part cannot be matched in multipole space.

`cosmo=` on the true arm is NOT optional: `thecov_kernels
--omega-m` moves the randoms' POSITIONS and nothing else, while `nz_raw` stays a
comoving density in DESI's FIDUCIAL frame. Without it the true arm differs in
DENSITY as well as geometry, which inflates every number by 2-5x.

THE PRODUCTION CELL
-------------------
Both `windowed_cov` AND `wmatrix` are on, which is `windowed_conv` and what the
generator emits; with `windowed_cov` alone the target-space numbers would be
the 1.572 corner rather than production. The DATA covariance is untouched by
the window matrix, which is why the data column compares either way.

Usage (from shapefit/, emulator env):
    python frozen_kernel_check.py --tracers LRG2 --omega-m 0.20 0.50
    python frozen_kernel_check.py --list
    python frozen_kernel_check.py --self-test
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import contextlib


from tracer_forecast_emulator.shapefit import core as sf_core  # noqa: E402  (before h5py-importing modules)
import numpy as np               # noqa: E402
from tracer_forecast_emulator.shapefit import fourier_space as fs  # noqa: E402
from tracer_forecast_emulator.shapefit import window_matrix as wmx  # noqa: E402
from tracer_forecast_emulator.shapefit.compare_to_desi import FID_SAMPLE  # noqa: E402
from tracer_forecast_emulator.util import (get_tracer_config, tracer_area, ntracers,  # noqa: E402
                  jeffreys,
                  thecov_kernel_path)

bao_core = sf_core.bao_core
from tracer_forecast_emulator.bao import windowed_cov as wc  # noqa: E402

TRACERS = ["BGS", "LRG1", "LRG2", "LRG3", "ELG2", "QSO"]
KMAX_COV = 0.2
KERNEL_KMIN = 0.01
ANALYSIS = "shapefit"

_PHYS = sf_core._PHYS_NAMES                       # qiso, qap, f_sigmar, m
_PAIRS = list(zip(*np.triu_indices(4, k=1)))


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
# `jeffreys` is util's -- see the note in bao/frozen_kernel_check.


def target_cov(targets) -> np.ndarray:
    """The 4x4 the ten emulator targets reconstruct.

    Not a re-derivation of anything: sigma_i and rho_ij ARE a full symmetric 4x4
    in polar form, so this is the label vector itself, read as a matrix. Scoring
    it is scoring what a trained emulator would be asked to reproduce.
    """
    s = np.array([targets[f"sigma_{n}"] for n in _PHYS], dtype=np.float64)
    C = np.diag(s ** 2)
    for i, j in _PAIRS:
        r = float(targets[f"rho_{_PHYS[i]}_{_PHYS[j]}"])
        C[i, j] = C[j, i] = r * s[i] * s[j]
    return C


# ---------------------------------------------------------------------------
# the arms
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _spy(extra):
    """Run `windowed_gaussian_cov` with `extra` merged in, keeping what went in
    and what came out.

    Intercepting the REAL call rather than rebuilding `pk_ext` keeps the theory
    input byte-identical across arms by construction; `cap["pk"]` is then
    compared across arms, which is the check that would catch an arm differing
    in something unintended (such as a density-frame mismatch).

    Patching the module object is sound because `core.py` imports
    `windowed_cov` inside the call, so it re-looks-up the attribute every time.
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


def _sample_for(tracer, om, n_factor):
    """Omega-basis sample at the requested Omega_m, fiducial everything else.

    Omega_m is NOT an emulator input -- the box samples (omega_cdm, omega_b, h,
    ln10A_s, n_s) and Omega_m falls out -- so it is set here the way
    `bao_core._to_bao_cosmo_params` does, by moving omega_cdm at fiducial h.

    NB `thecov_kernels` defines its own Omega_m as `omega_cdm = Om*h^2 -
    omega_b`, EXCLUDING the neutrino density, where this includes it. The two
    differ by omega_nu/h^2 ~ 0.0014 in Omega_m. Pre-existing and shared with the
    BAO harness, held identical across arms, and ~50x below the smallest step
    swept -- but it means the kernel's Om label and the theory's are not the
    same number to 4 decimal places.
    """
    h, ob = float(FID_SAMPLE["h"]), float(FID_SAMPLE["omega_b"])
    ocdm = float(om) * h * h - bao_core._OMEGA_NU_FID - ob
    if ocdm <= 0:
        raise ValueError(f"Om={om:.4f} too small: omega_cdm={ocdm:.4f} < 0")
    return {**FID_SAMPLE, "omega_cdm": ocdm,
            "N_tracers": float(ntracers(tracer, "dr1")) * float(n_factor)}


def run_arm(tracer, om, extra, *, n_factor=1.0, cap_out=None, coords="theta"):
    """One arm: (data cov, sigmas, rhos, pk_ext, target cov).

    `cap_out`, if given, is updated with the raw spy capture -- `ells` in
    particular, which the caller cannot otherwise recover: the fitted
    multipoles come from `observable.ells`. Additive, so existing callers
    are untouched.
    """
    cfg = get_tracer_config(tracer, data_release="dr1")
    W = wmx.fit_wmatrix(tracer)
    sample = _sample_for(tracer, om, n_factor)
    with _spy(extra) as cap:
        targets = fs.run_fisher(
            sample, tracer_bin=tracer, zrange=tuple(cfg["zrange"]),
            z_eff=float(cfg["z_eff"]), area=tracer_area(tracer, "dr1"),
            windowed_cov=True, wmatrix=W, coords=coords,
        )
    if cap_out is not None:
        cap_out.update(cap)
    if "C" not in cap:
        raise RuntimeError(f"{tracer}: windowed_gaussian_cov was never called -- "
                           f"the windowed path did not run")
    sig = np.array([targets[f"sigma_{n}"] for n in _PHYS], dtype=np.float64)
    rho = np.array([targets[f"rho_{_PHYS[i]}_{_PHYS[j]}"] for i, j in _PAIRS],
                   dtype=np.float64)
    return cap["C"], sig, rho, cap["pk"], target_cov(targets)


def compare(tracer, om, n_factor=1.0, joint=False):
    """frozen / frozen+full / true (/ joint) at one (tracer, Omega_m).

    `joint` adds windowed_cov's fourth branch -- kernels built at BOTH this density and
    this Omega_m -- and makes IT the reference. The `true` arm then stops being
    ground truth and becomes a scored approximation: it is kernels at the right
    geometry with the density REACHED BY the shot-noise block rescale, so scoring it
    against `joint` measures exactly whether that rescale survives off-fiducial
    geometry. That is the one question the edges of the box cannot answer.
    """
    theta = sf_core._to_shapefit_cosmo_params(_sample_for(tracer, om, n_factor))
    cosmo = bao_core.get_cosmo(("DESI", dict(theta)))

    arms = {
        "frozen":      dict(cosmo=None),
        "frozen+full": dict(cosmo=cosmo),
        "true":        dict(cosmo=cosmo, true_omega_m=float(om)),
    }
    if joint:
        arms["joint"] = dict(cosmo=cosmo, true_omega_m=float(om),
                             frame_fixed=False)
    arms["fidcoords"] = dict(cosmo=None)
    ref = "joint" if joint else "true"
    out = {}
    for name, extra in arms.items():
        C, sig, rho, pk, Ct = run_arm(
            tracer, om, extra, n_factor=n_factor,
            coords="fiducial" if name == "fidcoords" else "theta")
        out[name] = dict(C=C, sigma=sig, rho=rho, pk=pk, Ctgt=Ct)

    # The theory must be identical across the theta-coordinate arms; only the
    # kernels may differ.
    pk_ref = out["frozen"]["pk"]
    for name in [k for k in arms if k not in ("frozen", "fidcoords")]:
        d = float(np.max(np.abs(out[name]["pk"] - pk_ref)))
        if d > 0:
            raise RuntimeError(
                f"{tracer} Om={om}: theory input differs between 'frozen' and "
                f"'{name}' by {d:.3e}. The arms would then differ in the THEORY "
                f"as well as the kernels.")

    # And the covariances must NOT be identical: a silent no-op would score the
    # approximation against itself and report zero error.
    pairs = [("frozen", "frozen+full"), ("frozen", "true"), ("frozen", "fidcoords")]
    if joint:
        # `true` and `joint` differ ONLY in whether the density was rescaled or
        # built in. Identical would mean the joint kernel never loaded.
        pairs.append(("true", "joint"))
    for a, b in pairs:
        r = (np.linalg.norm(out[a]["C"] - out[b]["C"])
             / max(np.linalg.norm(out[a]["C"]), 1e-300))
        out[f"d({a},{b})"] = float(r)
        if r == 0.0:
            raise RuntimeError(
                f"{tracer} Om={om}: '{a}' and '{b}' covariances are IDENTICAL. "
                f"Either the argument did not reach thecov, or the true kernel "
                f"resolved to the fiducial file. Both would report zero error.")
    out["_ref"] = ref
    return out


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def _report(tracer, om, res):
    ref = res.get("_ref", "true")
    Ct, st, rt = res[ref]["C"], res[ref]["sigma"], res[ref]["rho"]
    print(f"\n{tracer}  Omega_m = {om:.4f}   "
          f"(||dC||/||C||: frozen->full {res['d(frozen,frozen+full)']:.4f}, "
          f"frozen->true {res['d(frozen,true)']:.4f})")
    print(f"  {'arm':<13}{'D_J data':>10}{'D_J tgt':>10}{'max|sig-1|':>12}"
          f"{'max|drho|':>11}   sigma ratios (" + ", ".join(_PHYS) + ")")
    print(f"  reference arm: {ref}")
    for name in [k for k in ("frozen", "frozen+full", "fidcoords", "true", "joint")
                 if k in res and k != ref]:
        s, r = res[name]["sigma"], res[name]["rho"]
        # NO D_J -> sigma conversion, in EITHER column. Both sqrt(D_J/2) and the
        # k=4 inversion of 0.5k(c^2+1/c^2-2) assume the fractional error is
        # UNIFORM across eigendirections; that assumption is false by 20-100x
        # on the BAO grid, where the error
        # concentrates in directions the Fisher never samples. sigma is
        # MEASURED here instead, from the arms themselves.
        err = max(abs(a / b - 1.0) for a, b in zip(s, st) if b > 0)
        drho = float(np.max(np.abs(r - rt)))
        ratios = "  ".join(f"{a/b:.4f}" for a, b in zip(s, st))
        print(f"  {name:<13}{jeffreys(res[name]['C'], Ct):>10.4f}"
              f"{jeffreys(res[name]['Ctgt'], res[ref]['Ctgt']):>10.5f}"
              f"{err:>11.2%}{drho:>11.4f}   {ratios}")


def _self_test(tracer):
    """Score the plumbing without an off-fiducial kernel: the frozen arm twice,
    expecting an exact null on the inputs and a roundoff floor on D_J."""
    print(f"self-test on {tracer}: frozen arm twice, expecting an exact null")
    om = 0.3152
    C1, s1, r1, pk1, t1 = run_arm(tracer, om, dict(cosmo=None))
    C2, s2, r2, pk2, t2 = run_arm(tracer, om, dict(cosmo=None))
    dj, djt = jeffreys(C1, C2), jeffreys(t1, t2)
    ok = (abs(dj) < 1e-8 and abs(djt) < 1e-8 and np.array_equal(s1, s2)
          and np.array_equal(r1, r2) and np.array_equal(pk1, pk2)
          and np.array_equal(C1, C2))
    print(f"  D_J data       {dj:.3e}   (roundoff floor; want < 1e-8)")
    print(f"  D_J tgt        {djt:.3e}")
    print(f"  sigma equal    {np.array_equal(s1, s2)}")
    print(f"  rho equal      {np.array_equal(r1, r2)}")
    print(f"  theory equal   {np.array_equal(pk1, pk2)}")
    print(f"  cov equal      {np.array_equal(C1, C2)}")
    print("  PASS" if ok else "  FAIL")
    return 0 if ok else 1


def _list_kernels(oms):
    print(f"{'tracer':<11}{'fiducial':>10}" + "".join(f"{f'Om={o:g}':>10}" for o in oms))
    for t in TRACERS:
        row = f"{t:<11}"
        p = thecov_kernel_path(t, 1.0, KERNEL_KMIN, ANALYSIS, KMAX_COV)
        row += f"{'yes' if p.exists() else '-':>10}"
        for o in oms:
            q = thecov_kernel_path(t, 1.0, KERNEL_KMIN, ANALYSIS, KMAX_COV,
                                   omega_m=o)
            row += f"{'yes' if q.exists() else '-':>10}"
        print(row)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracers", nargs="+", default=["LRG2"], choices=TRACERS)
    ap.add_argument("--omega-m", nargs="+", type=float, default=[0.20, 0.50])
    ap.add_argument("--n-factor", type=float, default=1.0,
                    help="density relative to DR1. The cosmology axis is what "
                         "this measures, so the default holds N fixed; vary it "
                         "only to check the two axes do not interact.")
    ap.add_argument("--joint", action="store_true",
                    help="Score against kernels built at BOTH n_factor "
                         "and Omega_m, making `true` a scored approximation "
                         "rather than the reference. Needs a joint kernel.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        _list_kernels(args.omega_m)
        return 0
    if args.self_test:
        return _self_test(args.tracers[0])

    rc = 0
    for t in args.tracers:
        for om in args.omega_m:
            p = thecov_kernel_path(t, 1.0, KERNEL_KMIN, ANALYSIS, KMAX_COV,
                                   omega_m=om)
            if not p.exists():
                print(f"\n{t} Omega_m={om:.4f}: no true kernel ({p.name}) -- "
                      f"skipping.")
                rc = max(rc, 2)
                continue
            _report(t, om, compare(t, om, n_factor=args.n_factor,
                                   joint=args.joint))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
