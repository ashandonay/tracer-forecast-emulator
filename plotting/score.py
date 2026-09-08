"""The two-panel Jeffreys-divergence figure, drawn identically for both analyses.

D_J answers two questions and they must not be read off one panel. The LEFT
panel is the covariance CHOICE: one ranked group per candidate, with both
estimators shown side by side rather than interleaved in a single flat list,
which is what hides the Fisher/MCMC pair inside a covariance. The RIGHT panel
is the estimator effect PER TRACER, drawn as Fisher (open ring) -> MCMC (filled
diamond) joined by an arrow, because the LENGTH of that connector is the
quantity of interest and a bar chart would show two values and leave the reader
to difference them by eye. It is a separate panel because a mean over bins
hides one tracer carrying a whole series.

Ranking is BETWEEN groups only, by the best estimator each can offer, so a
series' two bars stay adjacent -- that pairing is the comparison the panel is
for.
"""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from .conventions import MARKER_FISHER, MARKER_MCMC, MS_FISHER, MS_MCMC

_BAR_H = 0.38


@dataclass
class ScoreRow:
    """One candidate on the left panel.

    `mcmc` is None for a series with no chains. `note` is appended to the
    Fisher bar's text and `hatched` widens that lone bar and hatches it: both
    exist so a bar that is not comparable to the others -- a different
    cosmology, a shorter set of bins -- says so on the figure instead of
    sitting silently in the same ranking.
    """
    label: str
    colour: str
    fisher: float
    mcmc: float | None = None
    note: str = ""
    hatched: bool = False


def dj_equiv_sigma(dj, k):
    """D_J -> the uniform sigma error that alone would produce it.

    Inverts D_J = 0.5 k (c^2 + 1/c^2 - 2). A reference point only: it maps a
    scalar to a scalar, so it cannot say how much of a D_J is scale and how
    much is orientation.
    """
    if not np.isfinite(dj) or dj <= 0:
        return 0.0
    u = 1.0 + dj / k + np.sqrt((1.0 + dj / k) ** 2 - 1.0)
    return float(np.sqrt(u) - 1.0)


def score_figure(rows, per_tracer, tracers, out_path, *, suptitle,
                 left_title, right_title="Estimator effect, per tracer",
                 xlabel=r"$D_J$ vs DESI DR1   (0 = identical, lower is better)",
                 ylabel=r"$D_J$ vs DESI DR1", display=None, dpi=140):
    """Draw the figure and write it to `out_path`.

    `per_tracer` is {row label: {tracer: (fisher, mcmc)}} and supplies the
    right panel; a row missing from it simply draws nothing there.
    """
    rows = sorted(rows, key=lambda r: r.fisher if r.mcmc is None else r.mcmc)
    if not rows:
        print("  (nothing to plot)")
        return
    names = display or {}

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.5, 5.2),
                                   gridspec_kw={"width_ratios": [1.15, 1.0]})

    top = max(max(r.fisher, r.mcmc if r.mcmc is not None else 0.0)
              for r in rows) * 1.55
    # The text sits a fixed FRACTION of the axis past the bar end. The two
    # analyses' D_J run an order of magnitude apart, so an absolute offset is
    # a gap in one figure and an overlap in the other.
    pad = 0.012 * top
    for i, r in enumerate(rows):
        if r.mcmc is None:
            axL.barh(i, r.fisher, height=_BAR_H * (1.6 if r.hatched else 1.0),
                     color=r.colour, alpha=0.45 if r.hatched else 0.35,
                     hatch="///" if r.hatched else None,
                     edgecolor=r.colour, lw=1.2)
            axL.text(r.fisher + pad, i, f"{r.fisher:.3f}  Fisher{r.note}",
                     va="center", fontsize=8,
                     style="italic" if r.hatched else "normal")
            continue
        axL.barh(i - _BAR_H / 2, r.fisher, height=_BAR_H, color=r.colour,
                 alpha=0.35, edgecolor=r.colour, lw=1.2)
        axL.barh(i + _BAR_H / 2, r.mcmc, height=_BAR_H, color=r.colour,
                 alpha=0.9, edgecolor=r.colour, lw=1.2)
        axL.text(r.fisher + pad, i - _BAR_H / 2,
                 f"{r.fisher:.3f}  Fisher{r.note}", va="center", fontsize=8)
        axL.text(r.mcmc + pad, i + _BAR_H / 2,
                 f"{r.mcmc:.3f}  MCMC{r.note}", va="center", fontsize=8)
    axL.set_yticks(np.arange(len(rows), dtype=float))
    axL.set_yticklabels([r.label for r in rows], fontsize=9)
    axL.invert_yaxis()
    axL.set_xlim(0, top)
    axL.set_xlabel(xlabel)
    axL.set_title(left_title, fontsize=10)
    axL.grid(axis="x", alpha=0.3)

    tr = [t for t in tracers if any(t in p for p in per_tracer.values())]
    x = np.arange(len(tr))
    # No x-dodge: every series sits on its tracer's own x, so points are
    # directly comparable by eye and the Fisher->MCMC connector is vertical.
    for r in rows:
        per = per_tracer.get(r.label)
        if not per:
            continue
        fv = [per.get(t, (np.nan, np.nan))[0] for t in tr]
        mv = [per.get(t, (np.nan, np.nan))[1] for t in tr]
        for xi, a, b in zip(x, fv, mv):
            if np.isfinite(a) and np.isfinite(b):
                axR.annotate("", xy=(xi, b), xytext=(xi, a),
                             arrowprops=dict(arrowstyle="->", color=r.colour,
                                             lw=1.3, alpha=0.8))
        if np.any(np.isfinite(fv)):
            axR.plot(x, fv, MARKER_FISHER, mfc="none", color=r.colour,
                     ms=MS_FISHER, linestyle="none", label=f"{r.label} - Fisher")
        if np.any(np.isfinite(mv)):
            axR.plot(x, mv, MARKER_MCMC, color=r.colour, ms=MS_MCMC,
                     linestyle="none", label=f"{r.label} - MCMC")
    axR.set_xticks(x)
    axR.set_xticklabels([names.get(t, t) for t in tr], rotation=30, ha="right")
    axR.set_ylabel(ylabel)
    axR.set_title(right_title, fontsize=10)
    axR.legend(fontsize=7.5, loc="best")
    axR.grid(alpha=0.3)

    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"  wrote {out_path}")
