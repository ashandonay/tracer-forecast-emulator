#!/usr/bin/env python
"""Old config-space training labels against the new windowed-Fourier ones.

There is NO old Fourier set to compare against -- `training_data/dr1/base/`
holds four config versions from June and one fourier version from September, so
this necessarily crosses the two estimators. The gap it shows therefore bundles
every change at once and attributes none of them:

  * config space -> windowed Fourier space (different estimator entirely)
  * the de-wiggling fix (2026-07-16). Every June set inherited desilike's
    `with_now='peakaverage'` default where DESI's fiducial is Wallisch2018,
    which mislabelled by ~2x in places. config/v4 is 2026-06-19, so it is a
    PRE-FIX set and its labels are known-wrong, not merely old.
  * the randoms/NX n(z) rework, measured at ELG2 -19% and LRG +8%.
  * windowing, which the Fourier generator only reached in S151.

Read it as "how far the labels moved", not as a validation of either side.

Comparison method. The two sets do not share draws (40000 vs 4000) and their
N_tracers boxes differ -- June used a flat [0.50, 1.50] for every tracer, the
new sets use per-tracer design boxes -- so the labels are compared as functions
of Omega_m rather than row by row:

  * sigma is divided by hrdrag/hrdrag_fid ONLY where that law is actually
    present, which `hrdrag_slope` measures rather than assumes. It holds
    exactly in the new sets (slope -0.99) and NOT AT ALL in the June ones
    (+0.005), which predate S103.
  * rows are restricted to the N_tracers range the two boxes share, so the
    remaining density dependence is common to both.
  * what is plotted is the binned MEDIAN with an interquartile band. Means are
    useless here: sigma spans four decades across an Om ~ U(0.01, 0.99) prior.

Usage (from bao/, emulator env):
    python compare_training_sets.py
    python compare_training_sets.py --old config/v2 --tracers LRG2 ELG2
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core                                              # noqa: E402
from util import dr1_ntracers, plots_dir                 # noqa: E402

ROOT = Path("/home/ashandonay/scratch/bedcosmo/num_tracers/emulator/bao"
            "/training_data/dr1/base")
TRACERS = ["BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO"]
HRDRAG_FID = 99.08
NBARP0 = {"BGS": 2.37, "LRG1": 3.88, "LRG2": 3.67, "LRG3_ELG1": 2.76,
          "ELG2": 0.593, "QSO": 0.165}


def load(version: str, tracer: str):
    """Both splits stacked: the train/test cut is arbitrary for this purpose."""
    xs, ys = [], []
    for split in ("train", "test"):
        d = np.load(ROOT / version / f"{tracer}_{split}.npz")
        xs.append(d["x"])
        ys.append(d["y"])
        names = [str(n) for n in d["target_names"]]
    return np.vstack(xs), np.vstack(ys), names


def hrdrag_slope(x, y):
    """d log sigma / d log hrdrag, in a narrow Om slice so Om cannot leak in.

    MEASURED, not assumed. S103 made the 1/hrdrag law exact, but the June
    config sets predate it: their labels do not move with hrdrag AT ALL (slope
    +0.005, against -0.99 for the new sets), because hrdrag was a free prior
    parameter that never reached the covariance. Rescaling those labels by
    hrdrag/hrdrag_fid is therefore not a normalisation but a corruption -- the
    median draw sits near hrdrag 505, so it inflates them ~5x and manufactures
    a factor-3.7 "shift" that is entirely the rescale.
    """
    m = (x[:, 1] > 0.28) & (x[:, 1] < 0.36)
    if m.sum() < 50:
        return np.nan
    return float(np.polyfit(np.log(x[m, 2]), np.log(y[m, 0]), 1)[0])


def binned(om, val, edges):
    """Median and quartiles per Om bin, NaN where a bin is too thin to trust."""
    med, lo, hi, ctr = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (om >= a) & (om < b)
        ctr.append(0.5 * (a + b))
        if m.sum() < 8:
            med.append(np.nan), lo.append(np.nan), hi.append(np.nan)
            continue
        q = np.percentile(val[m], [25, 50, 75])
        lo.append(q[0]), med.append(q[1]), hi.append(q[2])
    return np.array(ctr), np.array(med), np.array(lo), np.array(hi)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", default="config/v4",
                    help="old set, relative to dr1/base (default config/v4, "
                         "the last June config run)")
    ap.add_argument("--new", default="fourier/v1")
    ap.add_argument("--tracers", nargs="+", default=TRACERS, choices=TRACERS)
    ap.add_argument("--bins", type=int, default=18)
    ap.add_argument("--out", default="bao_old_vs_new_labels.png")
    a = ap.parse_args()

    import matplotlib.pyplot as plt

    edges = np.linspace(0.05, 0.99, a.bins + 1)
    n = len(a.tracers)
    # Tracers across, target family down -- same orientation as the
    # frozen-kernel figures, so the two sets of plots read the same way.
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 8.6), squeeze=False)
    C_OLD, C_NEW = "tab:gray", "tab:red"

    for col, t in enumerate(a.tracers):
        N0 = dr1_ntracers(t)
        series = {}
        for tag, ver, c in (("old", a.old, C_OLD), ("new", a.new, C_NEW)):
            x, y, names = load(ver, t)
            sl = hrdrag_slope(x, y)
            # Only rescale a set whose labels actually carry the law.
            scales = abs(sl + 1.0) < 0.1
            series[tag] = (x, y, names, c, scales)
            print(f"  {t:10s} {tag:3s} {ver:11s} d log sigma / d log hrdrag = "
                  f"{sl:+.4f}  -> {'rescaled' if scales else 'AS IS'}")
        # Common N_tracers window: June used a flat [0.50, 1.50] for every
        # tracer and the new sets use per-tracer boxes, so without this the
        # curves would differ partly because they sample different densities.
        nlo = max(s[0][:, 0].min() for s in series.values()) / N0
        nhi = min(s[0][:, 0].max() for s in series.values()) / N0

        iso = len(series["new"][2]) == 1
        for row in (0, 1):
            ax = axes[row][col]
            if row == 0:
                ax.set_title(f"{t}     $\\bar nP_0$ = {NBARP0[t]:g}\n"
                             f"N/DR1 in [{nlo:.2f}, {nhi:.2f}]", fontsize=10)
            if row == 1 and iso:
                ax.set_axis_off()
                axes[0][col].set_xlabel("$\\Omega_m$")
                continue
            for tag, (x, y, names, c, scales) in series.items():
                keep = ((x[:, 0] / N0 >= nlo) & (x[:, 0] / N0 <= nhi))
                om, hr = x[keep, 1], x[keep, 2]
                for i, nm in enumerate(names):
                    is_rho = nm.startswith("rho")
                    if is_rho != bool(row):
                        continue
                    # sigma ~ 1/hrdrag EXACTLY where the law holds, so this
                    # removes that prior dimension outright. rho never scales
                    # with it, and neither does a pre-S103 set.
                    v = (y[keep, i] * (hr / HRDRAG_FID)
                         if scales and not is_rho else y[keep, i])
                    ctr, med, q1, q3 = binned(om, v, edges)
                    ls = "-" if i == 0 or is_rho else "--"
                    ax.plot(ctr, med, ls, color=c, lw=1.6,
                            label=f"{tag}  {nm}")
                    ax.fill_between(ctr, q1, q3, color=c, alpha=0.13, lw=0)
            ax.axvline(0.3152, ls=":", c="0.4", lw=1)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_yscale("log")
            if col == 0:
                ax.set_ylabel("$\\sigma$ targets" if row == 0
                              else "$\\rho(D_H, D_M)$")
            if row == 1:
                ax.set_xlabel("$\\Omega_m$")
            ax.legend(fontsize=7, framealpha=0.85)

    # The subtitle is DERIVED, not hardcoded: which corrections the gap bundles
    # depends entirely on which two sets are being compared, and a stale caption
    # here is worse than none. config/v5 vs fourier/v1 (both 2026-09) is a PURE
    # ESTIMATOR comparison -- same de-wiggling, same n(z), same S121, same
    # areas -- where config/v4 vs fourier/v1 bundled four changes at once.
    scaled = [tag for tag, s_ in series.items() if s_[4]]
    fig.suptitle(
        f"BAO training labels: {a.old} vs {a.new}\n"
        "binned median and IQR; $\\sigma$ rescaled to fiducial hrdrag where "
        f"the 1/hrdrag law holds (measured per set: {', '.join(scaled)})\n"
        + ("SAME EPOCH -- the gap is the ESTIMATOR (config Gaussian vs windowed "
           "Fourier) and nothing else"
           if a.old.startswith("config/v5") else
           "the gap bundles every change between the two sets, and attributes "
           "none of them"),
        fontsize=12)
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    out = plots_dir() / a.out
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
