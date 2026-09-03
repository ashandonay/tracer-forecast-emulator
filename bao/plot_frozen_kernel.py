#!/usr/bin/env python
"""BAO-grid frozen-kernel scaling figures.

A thin CLI over `desilike_emulator.plotting.frozen_kernel`, which holds
everything both analyses share. This file supplies only what is BAO-specific:
its `frozen_kernel_check`, the target labels, and the qiso channel mask.

All error views are SIGNED RELATIVE percentages.

Usage (from bao/, emulator env):
    python plot_frozen_kernel.py --collect --omega-m 0.20 0.50 0.65 0.80 0.95
    python plot_frozen_kernel.py --collect --axis density
    python plot_frozen_kernel.py --figure all
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core                                             # noqa: E402
import frozen_kernel_check as fkc                       # noqa: E402
from plotting import frozen_kernel as fk                # noqa: E402
from util import plots_dir                              # noqa: E402


def _channels(rec):
    """(sigma indices, rho indices) this bin actually carries.

    `_cov_to_sigma_triplet` returns three FINITE sigmas for every tracer, but a
    qiso bin is rank-1 in (DH, DM) by construction -- one dilation scales both --
    so its DH, DM and rho are degenerate rather than measured, and plotting them
    invents three curves out of one degree of freedom. `_target_cov` already
    uses the 1x1 in sigma_DV for those bins; this is the same rule for figures.
    """
    iso = rec.get("iso")
    if iso is None:
        iso = bool(core.is_iso_tracer_bin(rec["tracer"], "dr1"))
    return ((2,), ()) if iso else ((0, 1), (0,))


ANALYSIS = fk.Analysis(
    name="bao",
    fkc=fkc,
    cache=Path(__file__).resolve().parent / "frozen_kernel_scan.json",
    om_fid=float(core.FID_COSMOLOGY["Om"]),
    sigma_labels=("$\\sigma(D_H/r_d)$", "$\\sigma(D_M/r_d)$",
                  "$\\sigma(D_V/r_d)$"),
    rho_labels=("$\\rho(D_H, D_M)$",),
    colors={"BGS": "tab:green", "LRG1": "tab:blue", "LRG2": "tab:red",
            "LRG3_ELG1": "tab:orange", "ELG2": "tab:purple", "QSO": "tab:brown"},
    nbarp0={"BGS": 2.37, "LRG1": 3.88, "LRG2": 3.67, "LRG3_ELG1": 2.76,
            "ELG2": 0.593, "QSO": 0.165},
    channels=_channels,
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracers", nargs="+", default=fkc.TRACERS,
                    choices=fkc.TRACERS)
    ap.add_argument("--omega-m", nargs="+", type=float,
                    default=[0.20, 0.50, 0.65, 0.80, 0.95])
    ap.add_argument("--n-factors", nargs="+", type=float,
                    default=[0.35, 0.45, 1.35, 1.5, 1.6])
    ap.add_argument("--axis", choices=["cosmology", "density"],
                    default="cosmology",
                    help="'density' needs kernels built at those densities -- "
                         "joblist_bao_density.tsv is what builds them.")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--figure", choices=["summary", "targets", "density",
                                         "all"], default="all")
    a = ap.parse_args()

    iso = lambda t: core.is_iso_tracer_bin(t, "dr1")  # noqa: E731
    if a.collect:
        data = (fk.collect_density(ANALYSIS, a.tracers, a.n_factors, a.refresh, iso)
                if a.axis == "density"
                else fk.collect_cosmology(ANALYSIS, a.tracers, a.omega_m,
                                          a.refresh, iso))
    else:
        data = fk.load(ANALYSIS)
    if not data:
        print("no cached points -- run with --collect first")
        return 1
    d = plots_dir()
    if a.figure in ("summary", "all"):
        fk.figure_summary(ANALYSIS, data, d / "bao_frozen_kernel_summary.png")
    if a.figure in ("targets", "sigma", "rho", "all"):
        # One figure with sigma AND rho, matching the density axis. A BAO tracer
        # carries at most two sigmas and one rho, so they fit in one panel and
        # read better adjacent than across two files. (shapefit keeps them apart
        # -- four sigmas and six rhos in one panel would be unreadable.)
        fk.figure_targets(ANALYSIS, data, d / "bao_frozen_kernel_targets.png",
                          "all")
    if a.figure in ("density", "all") and any("n_factor" in r
                                              for r in data.values()):
        # D_J only, and sigma+rho in one panel: a BAO tracer carries at most two
        # sigmas and one rho on this axis, so worst-channel summaries would just
        # restate the per-target figure, and splitting rho into its own file
        # separates curves that are easier to read side by side.
        fk.figure_summary(ANALYSIS, data, d / "bao_density_summary.png",
                          "density", dj_only=True)
        fk.figure_targets(ANALYSIS, data, d / "bao_density_targets.png",
                          "all", "density")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
