#!/usr/bin/env python
"""Compare two Lya_QSO ratio tables: sigma(N)/sigma(N_nominal) and delta_rho against N.

    python plot_lya_table_compare.py OLD.npz NEW.npz [--labels "v1 (deployed)" "v2"]

Top row: the two tables' ratio_DH, ratio_DM and delta_rho against n_ratio = N/N_nominal.
Bottom row: NEW relative to OLD (percent for the ratios, difference for delta_rho).
The QSO cap (n_ratio 1.144) and the wide pool's maximum (2.78) are marked. Writes
util.plots_dir()/bao_lya_table_compare.png.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from tracer_forecast_emulator import util

_OLD, _NEW, _INK, _MUTED, _GRID, _BAND = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#f1f0ec"
_MARKS = ((1.144, "QSO cap"), (2.78, "wide-pool max"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--labels", nargs=2, default=["v1 (deployed)", "v2 (this branch)"])
    ap.add_argument("--range", type=float, nargs=2, default=[0.1, 10.0])
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    old, new = np.load(a.old), np.load(a.new)
    if not np.allclose(old["log_n_ratio"], new["log_n_ratio"]):
        raise ValueError("the two tables are on different n_ratio grids")
    r = np.exp(old["log_n_ratio"])
    keep = (r >= a.range[0]) & (r <= a.range[1])
    r, vo, vn = r[keep], old["values"][keep], new["values"][keep]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": _MUTED, "axes.labelcolor": _INK,
                         "xtick.color": _MUTED, "ytick.color": _MUTED})
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1]})
    titles = (r"$\sigma(D_H/r_d)$ ratio to nominal", r"$\sigma(D_M/r_d)$ ratio to nominal",
              r"$\Delta\rho$ from nominal")
    for j in range(3):
        top, bot = ax[0, j], ax[1, j]
        for a_ in (top, bot):
            a_.set_xscale("log")
            a_.axvspan(0.25, 2.78, color=_BAND, zorder=0, lw=0)
            a_.grid(True, color=_GRID, lw=0.6, zorder=1)
            for x, _ in _MARKS:
                a_.axvline(x, color=_MUTED, lw=0.8, ls=":", zorder=2)
            for s in ("top", "right"):
                a_.spines[s].set_visible(False)
        top.plot(r, vo[:, j], color=_OLD, lw=2, label=a.labels[0], zorder=3)
        top.plot(r, vn[:, j], color=_NEW, lw=2, label=a.labels[1], zorder=4)
        top.set_title(titles[j], color=_INK, fontsize=11)
        if j < 2:
            top.set_yscale("log")
            bot.plot(r, 100 * (vn[:, j] / vo[:, j] - 1), color=_INK, lw=2, zorder=3)
            bot.set_ylabel("new / old - 1 [%]" if j == 0 else "")
        else:
            bot.plot(r, vn[:, j] - vo[:, j], color=_INK, lw=2, zorder=3)
            bot.set_ylabel("new - old")
        bot.axhline(0, color=_MUTED, lw=0.8, zorder=2)
        bot.set_xlabel(r"$N / N_{\rm nominal}$")
    for x, lab in _MARKS:
        ax[0, 0].text(x * 1.04, 0.97, lab, transform=ax[0, 0].get_xaxis_transform(),
                      color=_MUTED, fontsize=8, va="top")
    ax[0, 0].text(0.26, 0.03, "pool range", transform=ax[0, 0].get_xaxis_transform(),
                  color=_MUTED, fontsize=8)
    ax[0, 0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.08))
    prov = f"old: {str(old['provenance'])}\nnew: {str(new['provenance'])}"
    fig.text(0.01, 0.005, prov, color=_MUTED, fontsize=7, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = util.plots_dir() / "bao_lya_table_compare.png"
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    print(f"wrote {out}")
    # Numbers at the marked points, for the record.
    for x in (0.25, 0.5, 1.144, 2.0, 2.78):
        i = int(np.argmin(np.abs(np.log(r) - np.log(x))))
        print(f"n_ratio {r[i]:.3f}: DH {vo[i,0]:.4f} -> {vn[i,0]:.4f} ({100*(vn[i,0]/vo[i,0]-1):+.1f}%), "
              f"DM {vo[i,1]:.4f} -> {vn[i,1]:.4f} ({100*(vn[i,1]/vo[i,1]-1):+.1f}%), "
              f"drho {vo[i,2]:+.4f} -> {vn[i,2]:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
