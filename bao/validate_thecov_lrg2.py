"""Validate `fkp_analytic_cov` against `thecov`, an independent implementation.

`fkp_analytic_cov` is our own coding of the FKP-1994 Gaussian formula. Nothing
had ever checked it against a separately written implementation, so a factor of
2, a (2 pi)^3, a mu-quadrature normalization or a wrong power of `w` in one of
the I_xy integrals would have been invisible: the pipeline would be
self-consistent and wrong. Its docstring claimed "Calibrated against thecov at
fid (see validate_thecov_lrg2.py)" -- this file, which did not exist, while
NORM_CALIB sat at its untuned default of 1.0. See shapefit CHANGELOG S103.

Why this matters now. shapefit S102/S103 found our P(k) covariance diagonal
running 2.7-4.3x DESI's EZmock on the four cosmic-variance-dominated bins while
agreeing to ~19% on the two shot-noise-dominated ones, and eliminated P (S103,
`--check pk`), the shot noise (S46) and any global volume error (it cannot be
regime-dependent) as causes. That leaves two candidates with OPPOSITE signs --
our CV-weighted integrals, or DESI's mocks under-representing cosmic variance
for dense tracers -- and no comparison against DESI can tell them apart. Two
codes on identical inputs can.

The test
--------
`fkp_analytic_cov` is explicitly the "Periodic-box / Padmanabhan limit", and its
own docstring gives the uniform-box reduction

    cov -> 2 (2 pi)^3 (P + 1/n)^2 / (V * V_k),   V_k = 4 pi k^2 dk

so `thecov.geometry.BoxGeometry(volume, nbar)` is the apples-to-apples
comparison: no window, no randoms, no cutsky machinery, nothing that could
masquerade as a bug in either code.

Ours is handed a SINGLE uniform slice, which also disposes of the FKP weight as
a confound: with one slice the w^4 in I_44/I_34/I_24 and the w^2 in I_22 cancel
identically (the reduction above is w-free), so the weight cannot influence the
comparison whatever P_FKP is set to.

Reading the result
------------------
* agree  -> our core formula and its normalization are right, and the 3-4x
            against DESI is NOT in this term. That puts it on the survey/FKP
            layer or on DESI's mock fidelity (S45's withdrawn claim).
* differ -> we have a bug. A discrepancy confined to the CV-dominated regime
            would match S102's regime dependence exactly; run with a low
            `--nbar` (shot-noise-dominated) and a high one to see which term
            carries it.

This validates the FORMULA in the box limit. It does NOT validate the n(z)
slicing or the FKP weighting across slices, which need `SurveyGeometry` and
randoms -- a separate and much heavier test.

Usage (from bao/, emulator env):
    python validate_thecov_lrg2.py
    python validate_thecov_lrg2.py --nbar 1e-5          # shot-noise dominated
    python validate_thecov_lrg2.py --nbar 3.9e-4 --volume 2.775 --tol 0.02
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from tracer_forecast_emulator.bao import fkp_analytic_cov as ours

# LRG2, DR1 z 0.6-0.8. nbar is mid-range from the vendored LRG2_desi_nx.csv
# (shapefit S86 quotes 3.5-4.0e-4 across the bin); volume is the geometric
# comoving shell volume in shapefit S45's V_geom column.
_NBAR = 3.9e-4          # (h/Mpc)^3
_VOLUME = 2.775         # (Gpc/h)^3
_KLIM = (0.02, 0.2, 0.005)


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nbar", type=float, default=_NBAR, help="(h/Mpc)^3")
    p.add_argument("--volume", type=float, default=_VOLUME, help="(Gpc/h)^3")
    p.add_argument("--tol", type=float, default=0.05,
                   help="fractional agreement required on the diagonal")
    args = p.parse_args()

    import thecov.covariance as tc
    import thecov.geometry as tg

    kmin, kmax, dk = _KLIM
    k = np.arange(kmin + dk / 2, kmax, dk)
    V = args.volume * 1e9                      # (Gpc/h)^3 -> (Mpc/h)^3

    # A smooth analytic P(k) standing in for the LRG2 fiducial. The point is
    # that BOTH codes see identical numbers, not that the numbers are the true
    # spectrum: a wrong factor shows up on any input, and an analytic form keeps
    # the test reproducible with no cosmology or CLASS dependence.
    P0 = 1.0e4 * (k / 0.05) ** -1.4
    P2 = 0.4 * P0
    P4 = 0.05 * P0

    nP = args.nbar * float(np.interp(0.1, k, P0))
    print("=== fkp_analytic_cov vs thecov, uniform box ===")
    print(f"  nbar = {args.nbar:.3e} (h/Mpc)^3   V = {args.volume} (Gpc/h)^3"
          f"   nP(k=0.1) = {nP:.3f}"
          f"   [{'cosmic-variance' if nP > 1 else 'shot-noise'} dominated]")
    print(f"  k in [{kmin}, {kmax}) step {dk} -> {k.size} bins\n")

    # ---- thecov ------------------------------------------------------------
    cov_t = tc.GaussianCovariance(tg.BoxGeometry(volume=V, nbar=args.nbar))
    cov_t.set_kbins(kmin, kmax, dk)
    cov_t.set_galaxy_pk_multipole(P0, 0, has_shotnoise=False)
    cov_t.set_galaxy_pk_multipole(P2, 2)
    cov_t.set_galaxy_pk_multipole(P4, 4)
    cov_t.set_shotnoise(1.0 / args.nbar)
    cov_t.compute_covariance(ells=(0, 2, 4))
    T00 = np.diag(np.asarray(cov_t.get_ell_cov(0, 0).cov))
    T22 = np.diag(np.asarray(cov_t.get_ell_cov(2, 2).cov))

    # ---- textbook closed form, as a third opinion --------------------------
    Vk = 4.0 * np.pi * k**2 * dk
    ref00 = 2.0 * (2.0 * np.pi) ** 3 * (P0 + 1.0 / args.nbar) ** 2 / (V * Vk)

    # ---- ours, single uniform slice ---------------------------------------
    slices = ours.NZSlices(z_mid=np.array([0.706]),
                           nbar=np.array([args.nbar]),
                           V=np.array([V]))
    blocks = ours.fkp_analytic_cov(
        k=k, P_ells_in=np.vstack([P0, P2, P4]), ells_in=(0, 2, 4),
        ells_obs=(0, 2), slices=slices, P_FKP=0.0)
    O00 = np.diag(np.asarray(blocks[(0, 0)]))
    O22 = np.diag(np.asarray(blocks[(2, 2)]))

    print(f"{'k':>7s} {'ours 00':>12s} {'thecov 00':>12s} {'ratio':>7s}"
          f" {'textbook':>12s} {'ours/txt':>9s}")
    for i in range(0, k.size, 6):
        print(f"{k[i]:>7.3f} {O00[i]:>12.4e} {T00[i]:>12.4e}"
              f" {O00[i] / T00[i]:>7.3f} {ref00[i]:>12.4e}"
              f" {O00[i] / ref00[i]:>9.3f}")

    r00, r22 = O00 / T00, O22 / T22
    rtx = O00 / ref00
    print(f"\n  ell=0  ours/thecov   : median {np.median(r00):.4f}   "
          f"range {r00.min():.4f}-{r00.max():.4f}")
    print(f"  ell=2  ours/thecov   : median {np.median(r22):.4f}   "
          f"range {r22.min():.4f}-{r22.max():.4f}")
    print(f"  ell=0  ours/textbook : median {np.median(rtx):.4f}   "
          f"range {rtx.min():.4f}-{rtx.max():.4f}")
    print(f"  ell=0  thecov/textbk : median {np.median(T00 / ref00):.4f}")

    ok = abs(np.median(r00) - 1) < args.tol and abs(np.median(r22) - 1) < args.tol
    print(f"\n  {'PASS' if ok else 'FAIL'} at tol={args.tol:.0%}: " + (
        "the two implementations agree, so the 3-4x against DESI is NOT in "
        "this term" if ok else
        "the implementations DISAGREE -- a bug in one of them, and the first "
        "thing to chase"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
