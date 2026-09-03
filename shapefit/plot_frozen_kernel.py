#!/usr/bin/env python
"""ShapeFit-grid frozen-kernel scaling figures.

A thin CLI over `desilike_emulator.plotting.frozen_kernel`, which holds
everything both analyses share. This file supplies only what is shapefit
specific: its `frozen_kernel_check`, the ten target labels, and the fact that
there is NO qiso split here -- every shapefit tracer carries the same four
sigmas and six correlations (core.py:172), so BGS has rho where on the BAO grid
it does not.

All error views are SIGNED RELATIVE percentages.

Usage (from shapefit/, emulator env):
    python plot_frozen_kernel.py --collect --omega-m 0.10 0.20 0.35 0.50 0.80 0.95
    python plot_frozen_kernel.py --collect --axis density --n-factors 0.35 1.5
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

import core as sf_core                                  # noqa: E402
import frozen_kernel_check as fkc                       # noqa: E402
from plotting import frozen_kernel as fk                # noqa: E402
from util import plots_dir                              # noqa: E402

_SIG = ("$\\sigma(q_{\\rm iso})$", "$\\sigma(q_{\\rm ap})$",
        "$\\sigma(f\\sigma_r)$", "$\\sigma(m)$")
_RHO = tuple(f"$\\rho$({fkc._PHYS[i]}, {fkc._PHYS[j]})"
             for i, j in fkc._PAIRS)

ANALYSIS = fk.Analysis(
    name="shapefit",
    fkc=fkc,
    cache=Path(__file__).resolve().parent / "frozen_kernel_scan.json",
    om_fid=0.3152,
    sigma_labels=_SIG,
    rho_labels=_RHO,
    colors={"BGS": "tab:green", "LRG1": "tab:blue", "LRG2": "tab:red",
            "LRG3": "tab:orange", "ELG2": "tab:purple", "QSO": "tab:brown"},
    nbarp0={"BGS": 2.37, "LRG1": 3.88, "LRG2": 3.668, "LRG3": 2.583,
            "ELG2": 0.593, "QSO": 0.165},
    # No iso/aniso split in full shape: every tracer carries all ten targets.
    channels=lambda rec: (tuple(range(4)), tuple(range(6))),
    # Ten curves share a panel, so the two families get DISJOINT palettes on top
    # of the marker-shape split. Sharing a four-colour set between them made
    # sigma(q_iso) and rho(qiso, qap) the same pink, separable only by marker.
    sigma_colors=("tab:red", "tab:blue", "tab:green", "tab:orange"),
    rho_colors=("tab:purple", "tab:brown", "tab:pink", "tab:olive",
                "tab:cyan", "tab:gray"),
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracers", nargs="+", default=fkc.TRACERS,
                    choices=fkc.TRACERS)
    ap.add_argument("--omega-m", nargs="+", type=float,
                    default=[0.10, 0.20, 0.35, 0.50, 0.80, 0.95])
    ap.add_argument("--n-factors", nargs="+", type=float, default=[0.35, 1.5])
    ap.add_argument("--axis", choices=["cosmology", "density"],
                    default="cosmology")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--figure", choices=["summary", "targets", "density",
                                         "all"], default="all")
    a = ap.parse_args()

    if a.collect:
        data = (fk.collect_density(ANALYSIS, a.tracers, a.n_factors, a.refresh)
                if a.axis == "density"
                else fk.collect_cosmology(ANALYSIS, a.tracers, a.omega_m,
                                          a.refresh))
    else:
        data = fk.load(ANALYSIS)
    if not data:
        print("no cached points -- run with --collect first")
        return 1
    d = plots_dir()
    if a.figure in ("summary", "all"):
        fk.figure_summary(ANALYSIS, data, d / "sf_frozen_kernel_summary.png")
    if a.figure in ("targets", "sigma", "rho", "all"):
        # One ROW per tracer, sigma left and rho right. The BAO figures put all
        # targets in one panel, which works at three of them; ten need ten
        # distinguishable colours, and the sigma/rho split is the natural place
        # to cut -- see `figure_targets_grid`.
        fk.figure_targets_grid(ANALYSIS, data,
                               d / "sf_frozen_kernel_targets.png")
    if a.figure in ("density", "all") and any("n_factor" in r
                                              for r in data.values()):
        fk.figure_summary(ANALYSIS, data, d / "sf_density_summary.png",
                          "density")
        fk.figure_targets_grid(ANALYSIS, data,
                               d / "sf_density_targets.png", "density")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
