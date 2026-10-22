"""Our n(z)-slice FKP integrals vs thecov's randoms-derived ones.

§108 localised the covariance discrepancy to something density-dependent, and
named the FKP integrals as the suspect: I_44 (n⁴w⁴), I_34 (n³w⁴), I_24 (n²w⁴),
normalised by I_22² (n²w²). §104's 0.02% box validation used ONE uniform slice,
which cancels w entirely, so it never tested them.

The two codes build the same quantity from different objects:

    ours     I_ij = sum_slices V_i n_i^i w_i^j       n(z) only
    thecov   I_ij = alpha * sum_randoms NZ^(i-1) WEIGHT_FKP^j WEIGHT

These agree in the continuum limit ONLY if the selection function is uniform
across the footprint at fixed z. It is not: completeness, tiling and imaging
weights vary on the sky, and I_ij with i > 1 is a high moment of n, so it feels
that variance. Our slices use the sky-AVERAGED n at each z.

What the covariance actually consumes is not the integrals separately but

    cov ~ (1/I_22^2) * (I_44 P^2 + 2 I_34 P + I_24)

so the last column is the one that matters -- it is the predicted covariance
ratio from the integrals ALONE, with no window kernels involved. Comparing it
against §108's measured ours/thecov factor splits that factor into an
I-integral part and a window-kernel part.

Usage (from bao/, emulator env):
    python i_integral_audit.py
    python i_integral_audit.py --tracers LRG2 QSO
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

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "shapefit"))
warnings.filterwarnings("ignore")

# §108's measured ours/thecov on the covariance diagonal, ell=0, at N=1.0.
_FACTOR = {"BGS": 3.363, "LRG1": 3.811, "LRG2": 3.789,
           "LRG3": 3.114, "ELG2": 1.701, "QSO": 1.787}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracers", nargs="+",
                   default=["BGS", "LRG1", "LRG2", "LRG3", "ELG2", "QSO"])
    p.add_argument("--n-factor", default="1.0")
    args = p.parse_args()

    from tracer_forecast_emulator.bao import fkp_analytic_cov as fac
    from tracer_forecast_emulator.bao import window_factor_per_tracer as wf

    kmin, kmax, dk = wf._KLIM
    k = np.arange(kmin + dk / 2, kmax, dk)

    rows = []
    for t in args.tracers:
        print(f"[{t}] ...", flush=True)
        P_ells, slices, cosmo = wf._multipoles_and_slices(t, k)
        g = wf._geometry(t, args.n_factor, cosmo)
        P0 = fac.fkp_p0_for(t)

        ours = dict(zip(("22", "44", "34", "24"),
                        fac._fkp_integrals(slices, P_FKP=P0)))
        theirs = {ij: float(g.I(ij)) for ij in ("22", "44", "34", "24")}

        # what the covariance consumes, evaluated at the FKP pivot so the P
        # weighting is the same one the weights were built for
        def comb(I):
            return (I["44"] * P0 ** 2 + 2 * I["34"] * P0 + I["24"]) / I["22"] ** 2

        rows.append((t, {ij: ours[ij] / theirs[ij] for ij in ours},
                     comb(ours) / comb(theirs)))
        print("      " + "  ".join(f"I{ij} {ours[ij]/theirs[ij]:6.3f}"
                                   for ij in ("22", "44", "34", "24"))
              + f"   cov {comb(ours)/comb(theirs):6.3f}", flush=True)

    print(f"\n{'tracer':>6s} {'I22':>7s} {'I44':>7s} {'I34':>7s} {'I24':>7s}"
          f" {'cov(I)':>8s} {'measured':>9s} {'residual':>9s}")
    for t, r, c in rows:
        meas = _FACTOR[t]
        print(f"{t:>6s} {r['22']:>7.3f} {r['44']:>7.3f} {r['34']:>7.3f} "
              f"{r['24']:>7.3f} {c:>8.3f} {meas:>9.3f} {meas/c:>9.3f}")
    print("\ncov(I)   = covariance ratio predicted by the I integrals alone")
    print("measured = §108's ours/thecov on the cov diagonal (ell=0)")
    print("residual = measured / cov(I); what the window kernels contribute")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
