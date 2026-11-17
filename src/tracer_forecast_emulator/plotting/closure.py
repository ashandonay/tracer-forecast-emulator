"""The stacked-panel CLOSURE figure, drawn identically for both analyses.

BAO and ShapeFit ask the same question of different numbers: for each tracer
bin, how close does our sigma come to DESI's published one, and how much of any
gap is the covariance rather than the estimator? That is one figure -- panels
stacked over a shared tracer axis, colour for the covariance, shape for the
estimator -- so it is drawn once here and fed by each pipeline's own gatherer.

CLOSURE in this repo's sense: the loop closes, the same DR1 data standing behind
both sides, NOT DESI's mock-recovery sense of the term. shapefit/CHANGELOG.md
S68 sets that out; nothing here is a recovery test against a known truth.

Closure is the primary reading, not the only one. The same figure also carries
comparisons internal to a pipeline -- Fisher against MCMC, one covariance
against another under --cov-series -- where DESI is one marker among several
rather than the thing being closed against.

WHAT A CALLER SUPPLIES

  panels      the rows, as `Panel(key, ylabel, correlation=...)`
  tracers     the x axis, in order, with optional `display` names
  series      one `Series` per covariance: its colour, and the Fisher and MCMC
              values keyed [tracer][panel key]
  reference   DESI, keyed [tracer][panel key]

A series is drawn, and appears in the legend, only where it has finite values.
That is what keeps a gathered-but-empty series (an M-projected bundle with no
Fourier counterpart, a covariance with no chains) from advertising itself in
the key over a panel that shows nothing.

RELATIVE MODE plots the deviation from the reference instead of the value,
because the absolute panels cannot be read as an error: each panel's marker gap
is in its own units, so equal gaps mean different percentages and the panels
are not comparable by eye. DESI becomes the zero line and every scale panel
shares one axis -- the closure reading, made direct.

A correlation panel is deviated as a plain DIFFERENCE, a scale panel as a
PERCENTAGE. A ratio for rho would be meaningless -- DESI's rho(D_H, D_M) is
-0.461, so "10%" is 0.046 and a sign flip inverts the reading.

No per-series mean is drawn. These bins differ in density and redshift, so an
average over them can sit near zero purely by cancellation between tracer types
and would read as an agreement that no individual bin has.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .conventions import (LW_DESI, LW_FISHER, MARKER_DESI, MARKER_FISHER,
                          MARKER_MCMC, MS_DESI, MS_FISHER, MS_MCMC, Z_DESI,
                          Z_ERRORBAR, Z_FISHER, Z_MCMC, area)

# Default half-widths of the shaded "close enough" band in relative mode: a
# percentage for a scale, an absolute difference for a correlation.
REL_BAND = {"scale": 10.0, "corr": 0.05}


@dataclass(frozen=True)
class Panel:
    """One row of the figure: which target, how to label it, how to deviate it."""
    key: str
    ylabel: str
    correlation: bool = False


@dataclass
class Series:
    """One covariance choice, in one colour, under both estimators.

    `fisher` and `mcmc` are keyed [tracer][panel key]; an mcmc entry is
    (value, seed rms). Either may be empty -- a Fisher-only series simply
    leaves `mcmc` unset and gets no diamond and no MCMC legend entry.
    """
    label: str
    colour: str
    fisher: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    mcmc: Mapping[str, Mapping[str, tuple]] = field(default_factory=dict)


def _finite(v):
    return v is not None and np.isfinite(v)


def _deviate(v, ref, correlation, relative):
    """Value as plotted: itself, or its deviation from the reference."""
    if not relative:
        return v
    if not _finite(ref):
        return np.nan
    if correlation:
        return v - ref
    return 100.0 * (v / ref - 1.0) if ref else np.nan


def closure_figure(panels, tracers, series, reference, out_path, *,
                    display=None, title="", reference_label="DESI published",
                    reference_name="DESI", relative=False, rel_band=None,
                    annotate=None, legend_fontsize=7, legend_loc="upper right",
                    dpi=160):
    """Draw the figure and write it to `out_path`.

    `annotate` names two point clouds as [(series index, "fisher"|"mcmc"), ...]
    whose ratio to the reference is printed beside each point, the first offset
    left and the second right. Fisher, MCMC and the reference all share an x,
    so separating the numbers in x is what keeps them apart; stacking them
    under the point overprints exactly the cases worth reading. Ignored in
    relative mode, where the axis already IS the comparison.
    """
    panels = list(panels)
    tracers = list(tracers)
    series = list(series)
    band = dict(REL_BAND, **(rel_band or {}))
    names = [(display or {}).get(t, t) for t in tracers]
    x = np.arange(len(tracers), dtype=float)

    def _values(src, key, correlation):
        """(x, y) for one series' one estimator, dropping absent tracers."""
        xs, ys, es = [], [], []
        for i, t in enumerate(tracers):
            v = (src.get(t) or {}).get(key)
            e = None
            if isinstance(v, (tuple, list)):
                v, e = v[0], v[1]
            if not _finite(v):
                continue
            ref = (reference.get(t) or {}).get(key, np.nan)
            xs.append(i)
            ys.append(_deviate(v, ref, correlation, relative))
            if e is not None and relative and not correlation:
                # Rescale the seed rms too, or the bar is in sigma units on a
                # percent axis.
                e = 100.0 * e / ref if _finite(ref) and ref else np.nan
            es.append(e)
        return xs, ys, es

    drawn_f = [False] * len(series)
    drawn_m = [False] * len(series)

    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3.0 * len(panels)),
                             sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, panel in zip(axes, panels):
        for xi in x:
            ax.axvline(xi, color="gray", alpha=0.25, linewidth=0.6)
        if relative:
            ax.axhline(0.0, color="black", lw=1.4, zorder=Z_DESI)
            b = band["corr" if panel.correlation else "scale"]
            ax.axhspan(-b, b, color="gray", alpha=0.12, zorder=0)
        else:
            xd, yd, _ = _values(reference, panel.key, panel.correlation)
            ax.scatter(xd, yd, marker=MARKER_DESI, s=area(MS_DESI),
                       color="black", linewidths=LW_DESI, zorder=Z_DESI)

        placed = []
        for si, s in enumerate(series):
            xf, yf, _ = _values(s.fisher, panel.key, panel.correlation)
            if xf:
                drawn_f[si] = True
                ax.scatter(xf, yf, marker=MARKER_FISHER, s=area(MS_FISHER),
                           facecolors="none", edgecolors=s.colour,
                           linewidth=LW_FISHER, zorder=Z_FISHER)
            xm, ym, em = _values(s.mcmc, panel.key, panel.correlation)
            if xm:
                drawn_m[si] = True
                if any(_finite(e) and e > 0 for e in em):
                    # A series may pair (value, rms) for some tracers and a
                    # bare value for others; matplotlib wants a number either
                    # way, and NaN draws no bar.
                    bars = [e if _finite(e) else np.nan for e in em]
                    ax.errorbar(xm, ym, yerr=bars, fmt="none", ecolor=s.colour,
                                elinewidth=1.3, capsize=4, capthick=1.3,
                                zorder=Z_ERRORBAR)
                ax.scatter(xm, ym, marker=MARKER_MCMC, s=area(MS_MCMC),
                           color=s.colour, linewidth=0, zorder=Z_MCMC)
            placed.append(((xf, yf), (xm, ym)))

        if annotate is not None and not relative:
            _annotate_ratios(ax, panel, tracers, reference, series, placed,
                             annotate)

        ax.set_ylabel(panel.ylabel + ("" if not relative else
                                      f"  $-$ {reference_name}"
                                      if panel.correlation else
                                      rf"  $/\,${reference_name} $-1$  [%]"))
        if not relative and not panel.correlation:
            # Anchor a SCALE at zero. rho is negative, so forcing the bottom to
            # zero there gives an inverted range and an empty panel.
            ax.set_ylim(0.0, None)
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.7, axis="y")

    axes[0].legend(handles=_legend(series, drawn_f, drawn_m, relative, band,
                                   reference_label, panels),
                   fontsize=legend_fontsize, loc=legend_loc)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(names, rotation=20)
    axes[0].set_title(title)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"  wrote {out_path}")


def _annotate_ratios(ax, panel, tracers, reference, series, placed, pair):
    """Ratio-to-reference labels for two point clouds, one left, one right.

    `pair` names them as [(series index, "fisher"|"mcmc"), ...]: with three
    series sharing one x there is only room for two sets of numbers, so the
    caller says which comparison the figure is for.
    """
    ref_at = {i: (reference.get(t) or {}).get(panel.key, np.nan)
              for i, t in enumerate(tracers)}
    for (idx, est), dx, ha in zip(pair, (-7, 7), ("right", "left")):
        xs, ys = placed[idx][0 if est == "fisher" else 1]
        for xi, yi in zip(xs, ys):
            ref = ref_at.get(xi)
            if not _finite(ref) or ref == 0:
                continue
            ax.annotate(f"{yi / ref:.2f}", (xi, yi), textcoords="offset points",
                        xytext=(dx, -12), ha=ha, fontsize=7,
                        color=series[idx].colour, zorder=Z_DESI,
                        annotation_clip=False)


def _legend(series, drawn_f, drawn_m, relative, band, reference_label, panels):
    if relative:
        has_corr = any(p.correlation for p in panels)
        lab = rf"$\pm${band['scale']:g}%"
        if has_corr:
            lab += rf" ($\pm${band['corr']:g} on $\rho$)"
        handles = [Line2D([0], [0], color="black", lw=1.4,
                          label=f"{reference_label} (zero line)"),
                   Line2D([0], [0], color="gray", lw=6, alpha=0.35, label=lab)]
    else:
        handles = [Line2D([0], [0], marker=MARKER_DESI, linestyle="",
                          markersize=MS_DESI, markeredgewidth=LW_DESI,
                          color="black", label=reference_label)]
    for s, has_f, has_m in zip(series, drawn_f, drawn_m):
        if has_f:
            handles.append(Line2D([0], [0], marker=MARKER_FISHER, linestyle="",
                                  markersize=MS_FISHER, markerfacecolor="none",
                                  markeredgecolor=s.colour,
                                  markeredgewidth=LW_FISHER,
                                  label=f"Fisher, {s.label}"))
        if has_m:
            handles.append(Line2D([0], [0], marker=MARKER_MCMC, linestyle="",
                                  markersize=MS_MCMC, markerfacecolor=s.colour,
                                  markeredgecolor="none",
                                  label=f"MCMC, {s.label} (error bar = seed rms)"))
    return handles
