"""Frozen-kernel scaling error: collection, caching and figures, for both grids.

The BAO and shapefit analyses ask the same two questions of the same machinery —
how wrong are the labels when the kernels are frozen in cosmology, and when the
density is reached by rescaling rather than rebuilding — but they compress to
different targets (3 sigmas + 1 rho against 4 + 6) and run on different grids.
Everything except that difference is shared, and lives here.

The analysis passes itself in as an `Analysis`: its `frozen_kernel_check` module
plus the target metadata. This file imports neither package, because `bao/` and
`shapefit/` both define `core`, `fourier_space` and `comparison_plots`, and
whichever is on `sys.path` first wins.

ALL error views are SIGNED RELATIVE percentages, `arm/true - 1`. The sign is
information -- on both grids the error crosses zero at the reference point and
changes direction through it, which any `max|.|` summary discards.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np


# Arm keys are internal; these are what a reader should see. Without the map the
# density legend said just "rescaled", which names one arm and never says what
# it is measured against -- the reference arm ("built", kernels constructed AT
# that point) is the zero line and so never gets a legend entry of its own.
# The dashed cosmology arm IS a rescale -- the same kind of analytic correction
# to a frozen kernel that S122 applies on the density axis, but for geometry:
# Tier 1 folds dV_fid/dV_new(z) into the shot-noise blocks, Tier 2 adds the
# cosmic-variance volume factor on blocks 0-8. Which arm SHIPS, and what each
# rescale does, live in the CHANGELOG and in windowed_cov -- not in a legend.
ARM_LABELS = {
    "frozen": "no rescale",
    "frozen+full": "cosmology rescale",
    "rescaled": "density rescale",
}
# The reference construction is in the FIRST title line ("... vs kernels built
# at that Omega_m / density"), so a second line restating it as the zero line
# was redundant. Kept out of the figures; it lives in the module docstring and
# in the CHANGELOG sections the numbers come from.


@dataclass
class Analysis:
    """Everything the shared code needs that differs between the two grids."""
    name: str                       # "bao" | "shapefit"
    fkc: object                     # the analysis's frozen_kernel_check module
    cache: Path
    om_fid: float
    sigma_labels: Sequence[str]
    rho_labels: Sequence[str]
    colors: dict
    nbarp0: dict
    # (record) -> (sigma indices to plot, rho indices to plot). BAO masks the
    # degenerate channels of a qiso bin; shapefit has no such split.
    channels: Callable[[dict], tuple]
    sigma_colors: Sequence[str] = field(default_factory=lambda: (
        "tab:pink", "tab:green", "tab:cyan", "tab:purple"))
    rho_colors: Sequence[str] = field(default_factory=lambda: (
        "tab:pink", "tab:green", "tab:cyan", "tab:purple", "tab:brown",
        "tab:olive"))


# ---------------------------------------------------------------------------
# cache
# ---------------------------------------------------------------------------
def load(an: Analysis) -> dict:
    return json.loads(an.cache.read_text()) if an.cache.exists() else {}


def save(an: Analysis, d: dict) -> None:
    an.cache.write_text(json.dumps(d, indent=1, sort_keys=True))


def _as_list(v):
    a = np.atleast_1d(np.asarray(v, dtype=float))
    return [None if not np.isfinite(x) else float(x) for x in a]


def _arm_record(an, arm, ref):
    return {"dj_data": an.fkc.jeffreys(arm["C"], ref["C"]),
            "dj_tgt": an.fkc.jeffreys(arm["Ctgt"], ref["Ctgt"]),
            "sigma": _as_list(arm["sigma"]), "rho": _as_list(arm["rho"])}


# ---------------------------------------------------------------------------
# collection
# ---------------------------------------------------------------------------
def collect_cosmology(an: Analysis, tracers, omegas, refresh=False, iso=None):
    """frozen / frozen+full against kernels built at that Omega_m."""
    from util import thecov_kernel_path
    data = load(an)
    for t in tracers:
        for om in omegas:
            key = f"{t}@{om:.4f}"
            if key in data and not refresh:
                print(f"  {key}: cached")
                continue
            if not thecov_kernel_path(t, 1.0, an.fkc.KERNEL_KMIN, an.name,
                                      an.fkc.KMAX_COV, omega_m=om).exists():
                print(f"  {key}: no true kernel -- skipped")
                continue
            try:
                res = an.fkc.compare(t, om)
            except Exception as exc:
                # A PARTIAL kernel raises here. Skip the point, keep the sweep:
                # `frozen_kernel_check.main` aborts, which is wrong for a plot
                # that should show whatever exists.
                print(f"  {key}: SKIPPED -- {str(exc).splitlines()[0][:88]}")
                continue
            tr = res["true"]
            rec = {"tracer": t, "omega_m": om,
                   "sigma_true": _as_list(tr["sigma"]),
                   "rho_true": _as_list(tr["rho"])}
            if iso is not None:
                rec["iso"] = bool(iso(t))
            for a in ("frozen", "frozen+full"):
                rec[a] = _arm_record(an, res[a], tr)
            data[key] = rec
            save(an, data)
            print(f"  {key}: done  (D_J tgt frozen {rec['frozen']['dj_tgt']:.5f})")
            _clear(an)
    return data


def collect_density(an: Analysis, tracers, n_factors, refresh=False, iso=None):
    """The block rescale against kernels BUILT at that density.

    Both arms at the FIDUCIAL cosmology, so the geometry is identical and this
    isolates the rescale -- where the cosmology sweep isolates frozen geometry.
    """
    from util import thecov_kernel_path
    data = load(an)
    for t in tracers:
        for nf in n_factors:
            key = f"{t}@n{nf:g}"
            if key in data and not refresh:
                print(f"  {key}: cached")
                continue
            if not thecov_kernel_path(t, nf, an.fkc.KERNEL_KMIN, an.name,
                                      an.fkc.KMAX_COV).exists():
                print(f"  {key}: no kernel at this density -- skipped")
                continue
            try:
                out = {}
                for arm, extra in (("rescaled", dict()),
                                   ("built", dict(frame_fixed=False))):
                    C, sig, rho, pk, Ct = an.fkc.run_arm(t, an.om_fid, extra,
                                                         n_factor=nf)
                    out[arm] = dict(C=C, sigma=sig, rho=rho, Ctgt=Ct)
                # Identical would mean frame_fixed never reached thecov and we
                # scored the rescale against itself -- the one answer this
                # measurement must not be able to fake.
                if np.array_equal(out["rescaled"]["C"], out["built"]["C"]):
                    raise RuntimeError("rescaled and built are IDENTICAL")
            except Exception as exc:
                print(f"  {key}: SKIPPED -- {str(exc).splitlines()[0][:88]}")
                continue
            b = out["built"]
            rec = {"tracer": t, "n_factor": nf,
                   "sigma_true": _as_list(b["sigma"]),
                   "rho_true": _as_list(b["rho"]),
                   "rescaled": _arm_record(an, out["rescaled"], b)}
            if iso is not None:
                rec["iso"] = bool(iso(t))
            data[key] = rec
            save(an, data)
            print(f"  {key}: done  (D_J tgt {rec['rescaled']['dj_tgt']:.5f})")
            _clear(an)
    return data


def _clear(an):
    """Drop the cached geometries: each is a multi-GB pickle and a full sweep
    would otherwise hold one per (tracer, Omega_m)."""
    try:
        import windowed_cov
        windowed_cov.clear_cache()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def points(data, tracer, axis):
    k = "omega_m" if axis == "cosmology" else "n_factor"
    return sorted((r for r in data.values()
                   if r["tracer"] == tracer and k in r), key=lambda r: r[k])


def xs(an, pts, axis):
    """x values with the REFERENCE point prepended.

    The reference (Omega_m fiducial, or n_factor 1) is exact by construction --
    there both arms load the same kernel file, so the error is identically zero.
    It is an ANCHOR, not a measurement, and `_draw` marks it differently for
    that reason: with only two measured points a filled marker at the anchor
    makes the curve read as a sharp V through a measured minimum, when the
    underlying shape is a smooth quadratic (S145c's D_J ~ k(dV/V)^2) that
    nobody has sampled near the bottom.
    """
    k = "omega_m" if axis == "cosmology" else "n_factor"
    return [an.om_fid if axis == "cosmology" else 1.0] + [p[k] for p in pts]


def _draw(ax, x, y, *, color, ls, marker, fill, lw=1.6, ms=6, label=None):
    """Plot a series in which x[0] is the exact-by-construction ANCHOR.

    The anchor (Omega_m fiducial, or n_factor 1) usually sits in the MIDDLE of
    the sampled range, not at its start, so the series is sorted by x before
    drawing -- otherwise the connecting line runs straight across the reference
    at a large value, implying an error where there is exactly none.

    The V that results is real: the error IS zero at the reference and grows
    both ways. What is NOT measured is the shape near the bottom, so the anchor
    carries a small hollow marker rather than the series marker, and with only
    two measured points the sides are pure interpolation across territory
    nobody has sampled (S145c's D_J ~ k(dV/V)^2 implies a smooth quadratic
    minimum, not a cusp).
    """
    order = np.argsort(np.asarray(x, dtype=float))
    xs_ = np.asarray(x, dtype=float)[order]
    ys_ = np.asarray(y, dtype=float)[order]
    anchor = int(np.where(order == 0)[0][0])
    ax.plot(xs_, ys_, color=color, ls=ls, lw=lw, label=label)
    meas = [i for i in range(len(xs_)) if i != anchor]
    ax.plot(xs_[meas], ys_[meas], color=color, ls="none", marker=marker,
            ms=ms, mfc=(color if fill else "none"), mec=color)
    ax.plot(xs_[anchor], ys_[anchor], color=color, ls="none", marker=".",
            ms=4.5, mfc="white", mec=color)


def _rel(a, b):
    """Signed relative error, arm against true. None/zero-safe."""
    return np.nan if (a is None or not b) else (a / b - 1.0)


def _grid(n):
    import matplotlib.pyplot as plt
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    return plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 4.6 * nrow),
                        squeeze=False)


def _tick_fmt(ax, key):
    """Pick tick precision from the axis SPAN, not from a fixed guess.

    A hardcoded "+.0%" / "+.3f" is right for the cosmology axis, where sigma
    moves by tens of percent and rho by tenths, and wrong for the density axis,
    where the block rescale is so accurate that the whole panel fits inside 2%
    and 3e-5. There the fixed formats collapsed every rho tick to "+0.000" and
    printed BGS's sigma axis as "-1%, -1%, +0%, +1%, +1%" -- five ticks, three
    distinct labels.

    Two significant figures on the tick SPACING is the rule; it reduces to the
    old formats whenever the old formats were adequate.
    """
    import numpy as _np
    t = ax.get_yticks()
    step = _np.min(_np.abs(_np.diff(t))) if len(t) > 1 else abs(t[0] or 1.0)
    if key == "sigma":
        # step is a fraction; "%" moves the point two places.
        d = max(0, int(_np.ceil(-_np.log10(step * 100))) + 1) if step > 0 else 0
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.{min(d, 4)}%}")
    else:
        d = max(2, int(_np.ceil(-_np.log10(step))) + 1) if step > 0 else 3
        if d > 5:      # below ~1e-5 a decimal string is unreadable
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.1e}")
        else:
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.{d}f}")


def _err(a, b, key):
    """Relative for sigma, ABSOLUTE for rho.

    A relative error on a correlation is not a meaningful quantity: rho is
    already dimensionless and bounded, and it passes through zero. On the
    shapefit grid rho(f_sigmar, m) runs +0.57 at Omega_m 0.20 down through
    +0.10 at 0.50 to -0.43 at 0.80, so each tracer's relative error spikes at
    whichever Omega_m happens to put that rho nearest zero -- LRG3 at 0.95 reads
    +182% off a built value of -0.031, from an absolute miss of 0.057, while
    LRG2 at 0.80 reads a mild +33% off an absolute miss of 0.142 that is
    genuinely the worst on the grid. The spike is a property of the denominator,
    not of the kernel. Delta rho ranks the same points the way the covariance
    does.
    """
    return _rel(a, b) if key == "sigma" else float(a) - float(b)


def _xlabel(axis):
    return ("$\\Omega_m$" if axis == "cosmology"
            else "$n_{\\rm factor}$  (design density / DR1)")


def figure_summary(an: Analysis, data, out, axis="cosmology"):
    """Two panels: the Jeffreys divergence on the data and target covariances.

    This figure exists to quantify OVERALL agreement with the target, which is
    exactly what D_J is for: it folds every sigma, every rho, scale and
    orientation together into one number per point. Per-channel behaviour
    belongs in `figure_targets`, where each target is drawn individually --
    summarising the channels back into a "worst one" here duplicated that at
    lower resolution and invited reading one channel as the whole story.

    Both D_J columns are kept, because they can rank the same two
    configurations OPPOSITELY (shapefit/S152): the data covariance answers "is
    this the same covariance", the target one "does it give the same forecast",
    and only the second is what the labels carry.
    """
    import matplotlib.pyplot as plt
    arms = (("frozen", "-", "o", True), ("frozen+full", "--", "s", False)) \
        if axis == "cosmology" else (("rescaled", "-", "o", True),)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    titles = ["$D_J$   DATA covariance",
              "$D_J$   TARGET covariance — what the LABELS carry"]
    ref = an.om_fid if axis == "cosmology" else 1.0
    for ax, ti in zip(axes, titles):
        ax.set_title(ti, fontsize=11)
        ax.axvline(ref, ls=":", c="0.4", lw=1)
        ax.set_xlabel(_xlabel(axis))
        ax.grid(alpha=0.3)
    for t, c in an.colors.items():
        pts = points(data, t, axis)
        if not pts:
            continue
        x = xs(an, pts, axis)
        for arm, ls, mk, fill in arms:
            kw = dict(color=c, ls=ls, marker=mk, fill=fill)
            _draw(axes[0], x, [0.0] + [p[arm]["dj_data"] for p in pts], **kw)
            _draw(axes[1], x, [0.0] + [p[arm]["dj_tgt"] for p in pts], **kw)
    axes[0].set_yscale("symlog", linthresh=1e-2)
    axes[1].set_yscale("symlog", linthresh=1e-4)
    handles = [plt.Line2D([], [], color=c, marker="o", ls="-",
                          label=f"{t}   $\\bar nP_0$={an.nbarp0[t]:g}")
               for t, c in an.colors.items() if points(data, t, axis)]
    handles += [plt.Line2D([], [], color="0.35", marker="o", ls="-",
                           label=ARM_LABELS.get(arms[0][0], arms[0][0]))]
    if len(arms) > 1:
        handles += [plt.Line2D([], [], color="0.35", marker="s", mfc="none",
                               ls="--",
                               label=ARM_LABELS.get(arms[1][0], arms[1][0]))]
    axes[0].legend(handles=handles, fontsize=8.5, loc="upper left")
    what = ("frozen kernels vs kernels built at that $\\Omega_m$"
            if axis == "cosmology" else
            "the block rescale vs kernels built at that density")
    what = ("COSMOLOGY axis: " if axis == "cosmology"
            else "DENSITY axis: ") + what
    fig.suptitle(f"{what}  ({an.name} grid, $k_{{\\rm max}}$ = "
                 f"{an.fkc.KMAX_COV:.2f})", fontsize=12)
    fig.tight_layout()
    fig.subplots_adjust(top=0.80)
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def figure_targets_grid(an: Analysis, data, out, axis="cosmology"):
    """One ROW per tracer, sigma in the left column and rho in the right.

    The alternative -- every target in one panel -- works at BAO's three but not
    at shapefit's ten: four sigmas and six correlations need ten distinct
    colours per panel, and the two families end up separable only by marker.
    Splitting them into columns lets each family reuse a short palette and gives
    each its own y-scale, which matters here because the ranges differ by two
    orders of magnitude between tracers (BGS spans 25%, LRG3's rho reaches
    -500%).
    """
    import matplotlib.pyplot as plt
    arms = (("frozen", "-", "o", True), ("frozen+full", "--", "s", False)) \
        if axis == "cosmology" else (("rescaled", "-", "o", True),)
    tracers = [t for t in an.colors if points(data, t, axis)]
    if not tracers:
        print(f"no {axis} points cached -- nothing to plot")
        return
    n = len(tracers)
    # TRANSPOSED: tracers across, target family down. Two wide rows read better
    # than two narrow columns -- every tracer's sigma sits on one eye line and
    # every tracer's rho on another, so the comparison that matters (how a
    # target behaves ACROSS tracers) is horizontal rather than diagonal.
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 8.4), squeeze=False)
    ref = an.om_fid if axis == "cosmology" else 1.0
    # First COLUMN that actually carries curves in each row. On the BAO grid an
    # isotropic bin has NO rho (`_channels` returns an empty tuple), so pinning
    # the legend to column 0 would drop the rho legend entirely when BGS leads.
    legend_col = {}
    for row, which in ((0, 0), (1, 1)):
        for col, t in enumerate(tracers):
            if an.channels(points(data, t, axis)[0])[which]:
                legend_col[row] = col
                break
    for col, t in enumerate(tracers):
        pts = points(data, t, axis)
        x = xs(an, pts, axis)
        si, ri = an.channels(pts[0])
        for row, (key, idx, labels, colors) in enumerate((
                ("sigma", si, an.sigma_labels, an.sigma_colors),
                ("rho", ri, an.rho_labels, an.rho_colors))):
            ax = axes[row][col]
            # Set BEFORE the empty-panel bail-out: a blanked rho panel still
            # leaves the tracer heading on the sigma panel above it.
            if row == 0:
                ax.set_title(f"{t}     $\\bar nP_0$ = {an.nbarp0[t]:g}",
                             fontsize=11)
            if not idx:
                # An isotropic BAO bin is rank-1 in (D_H, D_M), so it has one
                # sigma and no correlation at all. Blank the panel entirely --
                # left framed it inherits matplotlib's empty 0-1 limits and a
                # reference line at Omega_m fid, which reads as a real axis
                # whose curves failed to draw.
                ax.set_axis_off()
                # The sigma panel above is now the bottom visible one here.
                axes[0][col].set_xlabel(_xlabel(axis))
                continue
            for i in idx:
                for arm, ls, mk, fill in arms:
                    y = [0.0] + [_err(p[arm][key][i], p[f"{key}_true"][i], key)
                                 for p in pts]
                    _draw(ax, x, y, color=colors[i % len(colors)], ls=ls,
                          marker=mk, fill=fill, lw=1.4, ms=4.5,
                          label=labels[i] if arm == arms[0][0] else None)
            ax.axhline(0, c="0.4", lw=1)
            ax.axvline(ref, ls=":", c="0.4", lw=1)
            ax.grid(alpha=0.3)
            _tick_fmt(ax, key)
            if col == 0:
                ax.set_ylabel("$\\sigma$ targets\nrelative error" if row == 0
                              else "$\\rho$ targets\nabsolute error "
                                   "$\\Delta\\rho$")
            if row == 1:
                ax.set_xlabel(_xlabel(axis))
            # Colours are consistent along each row, so one legend per row is
            # enough -- repeating it under every tracer would cost more space
            # than the curves.
            if col == legend_col.get(row) and idx:
                ax.legend(fontsize=7, ncol=2, framealpha=0.85, loc="best")
    what = ("COSMOLOGY axis: frozen kernels vs kernels built at that "
            "$\\Omega_m$" if axis == "cosmology" else
            "DENSITY axis: the block rescale vs kernels built at that density")
    arm_note = ("     solid = " + ARM_LABELS.get(arms[0][0], arms[0][0])
                + ", open = " + ARM_LABELS.get(arms[1][0], arms[1][0])
                if len(arms) > 1 else "")
    fig.suptitle(f"{what}   ({an.name} grid){arm_note}", fontsize=12)
    fig.tight_layout()
    fig.subplots_adjust(top=0.90)
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def figure_targets(an: Analysis, data, out, kind="sigma", axis="cosmology"):
    """One panel per tracer, every target it carries, SIGNED relative.

    `kind="all"` draws the sigmas AND the rhos in the same panel. That is right
    when a tracer has few targets -- the BAO grid's two sigmas and one rho fit
    comfortably and are easier to compare adjacent than across two figures --
    and wrong for shapefit's four plus six, which is why the mode is opt-in.
    """
    import matplotlib.pyplot as plt
    arms = (("frozen", "-", "o", True), ("frozen+full", "--", "s", False)) \
        if axis == "cosmology" else (("rescaled", "-", "o", True),)
    tracers = [t for t in an.colors if points(data, t, axis)]
    if not tracers:
        print(f"no {axis} points cached -- nothing to plot")
        return
    fig, axes = _grid(len(tracers))
    # In "all" mode colour encodes WHICH target, linestyle encodes the arm, and
    # MARKER SHAPE encodes sigma vs rho. shapefit puts ten curves per panel (4
    # sigmas + 6 rhos) and colour alone cannot carry both the target identity
    # and the sigma/rho split at that count; the marker does the grouping so the
    # two families stay separable at a glance.
    if kind == "all":
        series = [("sigma", an.sigma_labels, an.sigma_colors, ("o", "s")),
                  ("rho", an.rho_labels, an.rho_colors, ("^", "v"))]
    else:
        series = [(kind,
                   an.sigma_labels if kind == "sigma" else an.rho_labels,
                   an.sigma_colors if kind == "sigma" else an.rho_colors,
                   None)]
    ref = an.om_fid if axis == "cosmology" else 1.0
    for ax, t in zip(axes.ravel(), tracers):
        pts = points(data, t, axis)
        x = xs(an, pts, axis)
        si, ri = an.channels(pts[0])
        for key, labels, colors, marks in series:
            idx = si if key == "sigma" else ri
            for i in idx:
                for j, (arm, ls, mk, fill) in enumerate(arms):
                    if marks is not None:
                        mk = marks[min(j, len(marks) - 1)]
                    y = [0.0] + [_rel(p[arm][key][i], p[f"{key}_true"][i])
                                 for p in pts]
                    _draw(ax, x, y, color=colors[i % len(colors)], ls=ls,
                          marker=mk, fill=fill, lw=1.3, ms=4.5,
                          label=labels[i] if arm == arms[0][0] else None)
        ax.axhline(0, c="0.4", lw=1)
        ax.axvline(ref, ls=":", c="0.4", lw=1)
        ax.set_title(f"{t}    $\\bar nP_0$ = {an.nbarp0[t]:g}", fontsize=11)
        ax.set_xlabel(_xlabel(axis))
        # Both arms run the SAME Fisher pipeline on the SAME theory and window;
        # the only difference is which kernel came off disk. So the quantity is
        # the error a wrong kernel puts into the target, and the subtitle
        # already names what "wrong" means on this axis. Naming the internal
        # arm variables here said less and read worse.
        ax.set_ylabel("relative error in the target")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
        ax.grid(alpha=0.3)
        nlab = len(ax.get_legend_handles_labels()[1])
        ax.legend(fontsize=6.5 if nlab > 6 else 7.5,
                  ncol=3 if nlab > 6 else 2, framealpha=0.85)
    for ax in axes.ravel()[len(tracers):]:
        ax.axis("off")
    what = ("COSMOLOGY axis: frozen kernels vs kernels built at that "
            "$\\Omega_m$" if axis == "cosmology" else
            "DENSITY axis: the block rescale vs kernels built at that density")
    sym = {"sigma": "$\\sigma$", "rho": "$\\rho$"}.get(
        kind, "$\\sigma$ and $\\rho$")
    # Only worth saying when there are two arms to tell apart. With one, the
    # first title line already names it.
    arm_note = ("     solid = " + ARM_LABELS.get(arms[0][0], arms[0][0])
                + ", open = " + ARM_LABELS.get(arms[1][0], arms[1][0])
                if len(arms) > 1 else "")
    fig.suptitle(f"{what}   ({an.name} grid)\n"
                 f"{sym} targets{arm_note}", fontsize=11)
    nrow = int(np.ceil(len(tracers) / min(3, len(tracers))))
    fig.tight_layout()
    fig.subplots_adjust(top={1: 0.76, 2: 0.87}.get(nrow, 0.90))
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def figure_cov_matrix(an: Analysis, tracer, n_factor, out, *, quantity="cov",
                      lim=None, corr_floor=1e-3, rho_floor=0.02):
    """The density rescale drawn element by element, not compressed to a scalar.

    `figure_summary` and `figure_targets_grid` report what the rescale costs the
    LABELS -- one D_J, or a handful of sigmas and rhos. This shows the matrix the
    rescale actually acts on, which is where a block-structure error would be
    visible and a scalar summary would not be.

    Left and centre are |C| on a shared log scale, at n=1 and at `n_factor`, BOTH
    from kernels built at that density. Right is what the (1, r, r^2) block
    rescale of the n=1 kernels costs against the built ones.

    THE RIGHT PANEL IS THE ONLY ONE THAT MEASURES ANYTHING, and it has to be
    built this way. Differencing production's C(n=1) against production's
    C(n_factor) is CIRCULAR: `core.py` calls `windowed_gaussian_cov` with
    `frame_fixed` at its default True, so both come from the SAME n=1 kernel and
    every element then lands inside [0, r^2-1] by construction -- the arithmetic
    drawn back, not a test of it. The `built` arm (`frame_fixed=False`) is what
    makes it a measurement; `collect_density`'s "rescaled and built are
    IDENTICAL" guard is the same concern in scalar form.

    BLANK CELLS MEAN THREE DIFFERENT THINGS, kept visually apart because two of
    them are easy to misread as "the rescale is exact here":

      * white   -- lower triangle, or structurally zero. thecov couples modes
                   only within +-dk_max bins (7 on the BAO grid), so outside
                   that band the covariance is EXACTLY 0.0 rather than small:
                   74% of the upper triangle at LRG2. They are blanked and not
                   clipped, because log10(0 + eps) would otherwise render as the
                   DARKEST colour in panels 1-2 -- "very small" where the truth
                   is "absent" -- while panel 3 left them white, so the same
                   cells would carry two meanings across one figure.
      * grey    -- inside the band, but excluded from the ratio because
                   |corr| < `corr_floor`: real, merely too small to divide by.
    The same-k CROSS-multipole cells near a sign change of C fall in the grey
    class too, via `rho_floor`. They were once ringed and labelled; that was
    clutter. They are 6 of 1222 plotted cells at LRG2, carry |rho| < 0.02, and
    are physically negligible -- Cov[P0, P2] simply passes through zero (the
    quadrupole moment of [P + 1/n]^2 changes sign, near k ~ 0.11 at n = 0.35 and
    k ~ 0.18 at n = 1). Excluding them is necessary; ADVERTISING them implied
    they were a finding.

    Note `rho_floor` is deliberately applied ONLY to the same-k cross-multipole
    diagonal. Across two densities that whole diagonal is ill-conditioned, but
    here both arms sit at the SAME density and their zero crossings nearly
    coincide, so it is mostly sound (LRG2: median -8.4%, against -7.4% for the
    matrix) and masking it wholesale would hide the very cells being measured.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    cap = {}
    arms = {}
    for key, nf, extra in (("n1", 1.0, dict()),
                           ("built", n_factor, dict(frame_fixed=False)),
                           ("rescaled", n_factor, dict())):
        C = an.fkc.run_arm(tracer, an.om_fid, extra, n_factor=nf,
                           cap_out=cap)[0]
        arms[key] = np.asarray(C, dtype=np.float64)
    ells = cap.get("ells") or (0, 2)
    B, R, C1 = arms["built"], arms["rescaled"], arms["n1"]
    # The one answer this figure must not be able to fake.
    if np.array_equal(R, B):
        raise RuntimeError(
            f"{tracer}@n{n_factor:g}: rescaled and built are IDENTICAL -- "
            "frame_fixed never reached thecov, so panel 3 would be circular")

    if quantity not in ("cov", "corr"):
        raise ValueError(f"quantity must be 'cov' or 'corr', got {quantity!r}")

    nk = B.shape[0] // len(ells)
    tri = np.triu(np.ones_like(B, dtype=bool))
    s = np.sqrt(np.outer(np.diag(B), np.diag(B)))
    struct = (~tri) | (B == 0.0)              # symmetry, or outside the band
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.abs(B) / s

    def _corr(M):
        sd = np.sqrt(np.diag(M))
        return M / np.outer(sd, sd)

    if quantity == "corr":
        # rho is BOUNDED, and a difference of two rho needs no denominator, so
        # the ratio view's entire conditioning problem disappears: no floors, no
        # grey, nothing dropped but the structural zeros. The trade is real
        # though -- the amplitude divides out (rho's diagonal is 1 by
        # construction), so this view shows only whether the rescale distorts the
        # correlation STRUCTURE and is blind to the ~4x variance growth that is
        # the rescale's main job. The two modes are complementary, not
        # substitutes.
        struct = struct | np.eye(B.shape[0], dtype=bool)   # rho_ii == 1, no info
        keep = ~struct
        P = np.where(keep, _corr(R) - _corr(B), np.nan)
        M1, M2 = np.where(struct, np.nan, _corr(C1)), np.where(struct, np.nan,
                                                               _corr(B))
        vmax = float(np.nanmax(np.abs(np.concatenate([M1[~struct],
                                                      M2[~struct]]))))
        vmin = -vmax
        lim = float(lim) if lim is not None else float(
            np.ceil(np.nanmax(np.abs(P)) * 100) / 100)
    else:
        keep = tri & ~struct & (corr > corr_floor)
        # Same-k cross-multipole cells, every ell pair rather than just (0, 2).
        idx = np.arange(nk)
        for a in range(len(ells)):
            for b in range(a + 1, len(ells)):
                ii, jj = a * nk + idx, b * nk + idx
                bad = corr[ii, jj] < rho_floor
                keep[ii[bad], jj[bad]] = False
        with np.errstate(divide="ignore", invalid="ignore"):
            P = np.where(keep, 100.0 * (R - B) / np.abs(B), np.nan)
        M1 = np.where(struct, np.nan, np.log10(np.abs(C1) + 1e-300))
        M2 = np.where(struct, np.nan, np.log10(np.abs(B) + 1e-300))
        vmax = float(np.nanmax(M2))
        vmin = vmax - 5.0
        lim = 20.0 if lim is None else float(lim)

    # constrained_layout, NOT tight_layout: the latter does not reserve space
    # for a colorbar created with `ax=`, and the shared log10|C| bar ended up
    # drawn over panel 2.
    #
    # Two SUBFIGURES rather than a flat 1x3. Panels 1-2 are the same quantity on
    # one shared scale and panel 3 is a different one with its own, so the pair
    # is set tight together with their bar to the right of BOTH -- a flat row
    # spaces all three equally and the shared bar then reads as belonging to
    # panel 2 alone.
    fig = plt.figure(figsize=(17, 5.4), constrained_layout=True)
    sf_l, sf_r = fig.subfigures(1, 2, width_ratios=(2.02, 1.0), wspace=0.0)
    ax_l = sf_l.subplots(1, 2, gridspec_kw=dict(wspace=0.06))
    ax_r = sf_r.subplots(1, 1)
    axes = [ax_l[0], ax_l[1], ax_r]
    cm = plt.get_cmap("RdBu_r" if quantity == "corr" else "viridis").copy()
    cm.set_bad("white")
    for ax, M, lab in ((axes[0], M1, "$n_{\\rm factor}=1.0$"),
                       (axes[1], M2, f"$n_{{\\rm factor}}={n_factor:g}$")):
        im0 = ax.imshow(M, vmin=vmin, vmax=vmax, cmap=cm)
        ax.set_title(f"{lab}   —   kernels BUILT at this $n$", fontsize=11)
    cb0 = sf_l.colorbar(im0, ax=list(ax_l), fraction=0.030, pad=0.015,
                        extend="neither" if quantity == "corr" else "min")
    cb0.set_label("$\\rho$   (diagonal blanked: $\\rho_{ii}=1$)"
                  if quantity == "corr" else "$\\log_{10}|C|$", fontsize=10)

    cm2 = plt.get_cmap("RdBu_r").copy()
    cm2.set_bad("0.86")                       # grey = excluded, NOT zero
    im = axes[2].imshow(P, cmap=cm2, vmin=-lim, vmax=lim)
    # Repaint the structural cells white, so grey keeps its one meaning.
    axes[2].imshow(np.where(struct, 1.0, np.nan),
                   cmap=ListedColormap(["white"]), vmin=0, vmax=1)
    med = float(np.nanmedian(P))
    axes[2].set_title(
        "density rescale $-$ built\n"
        "$\\Delta\\rho = \\rho_{\\rm resc}-\\rho_{\\rm built}$"
        if quantity == "corr" else
        "density rescale $-$ built, relative to built\n"
        "$100\\,[\\,C_{\\rm resc}-C_{\\rm built}\\,]"
        "/|C_{\\rm built}|$", fontsize=11)
    # extend= is not decoration: in cov mode the tails are otherwise clipped
    # SILENTLY, and they are exactly the near-zero-crossing cells. In corr mode
    # `lim` is derived from the data, so nothing is out of range.
    cb = sf_r.colorbar(im, ax=axes[2], fraction=0.046, pad=0.03,
                       extend="neither" if quantity == "corr" else "both")
    cb.set_label("$\\Delta\\rho$" if quantity == "corr"
                 else "rescale error  [%]", fontsize=10)

    for ax in axes:
        for q in range(1, len(ells)):
            ax.axhline(q * nk - 0.5, c="0.5", lw=0.9)
            ax.axvline(q * nk - 0.5, c="0.5", lw=0.9)
        ticks = [q * nk + nk // 2 for q in range(len(ells))]
        labs = [f"$P_{{{l}}}$" for l in ells]
        ax.set_xticks(ticks), ax.set_xticklabels(labs)
        ax.set_yticks(ticks), ax.set_yticklabels(labs)

    frac = float(np.mean(np.abs(P[np.isfinite(P)]) <= lim))
    if quantity == "corr":
        p95 = float(np.nanpercentile(np.abs(P), 95))
        head = (f"CORRELATION. The $(1, r, r^2)$ block rescale shifts $\\rho$ by "
                f"a median ${med:+.4f}$ against rebuilt kernels\n"
                f"(95% of cells within $|\\Delta\\rho| < {p95:.3f}$) — the "
                f"correlation STRUCTURE survives; the amplitude, which this view "
                f"divides out, does not")
    else:
        head = (f"COVARIANCE. The $(1, r, r^2)$ block rescale costs a median "
                f"${med:+.1f}\\%$ against rebuilt kernels\n"
                f"({frac * 100:.1f}% of cells within $\\pm{lim:g}\\%$) — the "
                f"frozen window SHAPE, which the rescale cannot move")
    fig.suptitle(f"{tracer} windowed Gaussian, $\\Omega_m={an.om_fid:g}$ — "
                 f"upper triangle.  {head}", fontsize=11.5)
    fig.savefig(out, dpi=140)
    if quantity == "corr":
        print(f"wrote {out}  (median d_rho {med:+.5f}, "
              f"max |d_rho| {np.nanmax(np.abs(P)):.4f})")
    else:
        print(f"wrote {out}  (median {med:+.2f}%, {frac:.1%} within ±{lim:g}%)")


def run_cli(an: Analysis, argv=None, *, prefix, doc, omega_default,
            nfac_default, tracers, iso=None, density_help=None):
    """The shared `main()` for both grids' `plot_frozen_kernel.py`.

    The two drivers' `main()` bodies were 48 of ~75 lines identical, and every
    difference between them is data rather than logic: a filename prefix, two
    default grids, one help string, and whether the grid has a qiso split. So
    they are arguments here and the flow lives once.

    What stays in each driver is what genuinely differs -- the `Analysis` itself
    (its `frozen_kernel_check` module, target labels, colours, channel mask) and
    the module docstring. That was already the split for the figures; this
    extends it to the CLI, which had drifted out of it.
    """
    import argparse
    from util import plots_dir

    ap = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracers", nargs="+", default=list(tracers),
                    choices=list(tracers))
    ap.add_argument("--omega-m", nargs="+", type=float,
                    default=list(omega_default))
    ap.add_argument("--n-factors", nargs="+", type=float,
                    default=list(nfac_default))
    ap.add_argument("--axis", choices=["cosmology", "density"],
                    default="cosmology", help=density_help)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--figure", choices=["summary", "targets", "density",
                                         "covmatrix", "all"], default="all")
    ap.add_argument("--cov-tracer", default="LRG2",
                    help="tracer for --figure covmatrix")
    ap.add_argument("--cov-n-factor", type=float, default=0.35,
                    help="needs kernels BUILT at this density -- the figure "
                         "refuses to draw a rescale against itself")
    ap.add_argument("--cov-quantity", choices=["cov", "corr"], default="cov",
                    help="'cov' shows the rescale error as a PERCENTAGE, which "
                         "needs floors where C passes through zero; 'corr' "
                         "shows an absolute delta-rho, which needs none but "
                         "divides the amplitude out. Complementary.")
    a = ap.parse_args(argv)

    d = plots_dir()
    if a.figure == "covmatrix":
        # Deliberately NOT part of "all", and deliberately ahead of the cache
        # guard: it rebuilds three covariances from scratch and reads none of
        # the cached scalars, so requiring --collect first would be spurious.
        figure_cov_matrix(an, a.cov_tracer, a.cov_n_factor,
                          d / f"{prefix}_{a.cov_quantity}_matrix_"
                              f"{a.cov_tracer}_n{a.cov_n_factor:g}.png",
                          quantity=a.cov_quantity)
        return 0

    if a.collect:
        data = (collect_density(an, a.tracers, a.n_factors, a.refresh, iso)
                if a.axis == "density"
                else collect_cosmology(an, a.tracers, a.omega_m, a.refresh,
                                       iso))
    else:
        data = load(an)
    if not data:
        print("no cached points -- run with --collect first")
        return 1
    if a.figure in ("summary", "all"):
        figure_summary(an, data, d / f"{prefix}_frozen_kernel_summary.png")
    if a.figure in ("targets", "sigma", "rho", "all"):
        # One ROW per tracer, sigma left and rho right. The split lets rho carry
        # ABSOLUTE error while sigma stays relative, which is the measure a
        # correlation actually wants -- and on the shapefit grid ten targets in
        # one panel would need ten distinguishable colours.
        figure_targets_grid(an, data, d / f"{prefix}_frozen_kernel_targets.png")
    if a.figure in ("density", "all") and any("n_factor" in r
                                              for r in data.values()):
        # D_J only: worst-channel summaries would just restate the per-target
        # figure.
        figure_summary(an, data, d / f"{prefix}_density_summary.png", "density")
        figure_targets_grid(an, data, d / f"{prefix}_density_targets.png",
                            "density")
    return 0
