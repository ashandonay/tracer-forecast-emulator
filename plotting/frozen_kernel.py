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
# cosmic-variance volume factor on blocks 0-8. Calling it "frozen + full
# correction" hid that parallel and made the cosmology figure look like it was
# not testing a rescale at all.
ARM_LABELS = {
    "frozen": "no rescale  (production)",
    # What each rescale DOES stays in the CHANGELOG and in windowed_cov, not in
    # a legend: the cosmology one folds dV_fid/dV_new(z) into the shot-noise
    # blocks and multiplies the CV blocks by a volume factor, which is a slide's
    # worth of explanation and unreadable crammed into a suptitle.
    "frozen+full": "cosmology rescale  (gated off)",
    "rescaled": "density rescale  (production)",
}
REFERENCE_NOTE = {
    "cosmology": "all curves are measured against kernels built at that "
                 "$\\Omega_m$, which is the zero line",
    "density": "all curves are measured against kernels built at that density, "
               "which is the zero line",
}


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


def worst_signed(rec, arm, kind, idx):
    """The largest-|.| channel's SIGNED relative error.

    `max|.|` throws the sign away, which on these grids is the most legible
    feature -- every tracer crosses zero at the reference and flips through it,
    and ELG2's POSITIVE error at Omega_m 0.50 against every other tracer's
    negative one (bao/S108's sign break) is invisible in an absolute summary.
    This keeps the worst channel's magnitude AND its direction.
    """
    key = "sigma" if kind == "sigma" else "rho"
    vals = [_rel(rec[arm][key][i], rec[f"{key}_true"][i]) for i in idx]
    vals = [v for v in vals if np.isfinite(v)]
    return max(vals, key=abs) if vals else np.nan


# ---------------------------------------------------------------------------
# figures -- all views are SIGNED RELATIVE percentages
# ---------------------------------------------------------------------------
def _grid(n):
    import matplotlib.pyplot as plt
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    return plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 4.6 * nrow),
                        squeeze=False)


def _xlabel(axis):
    return ("$\\Omega_m$" if axis == "cosmology"
            else "$n_{\\rm factor}$  (design density / DR1)")


def figure_summary(an: Analysis, data, out, axis="cosmology", dj_only=False):
    """Four panels: both D_J views, and the worst sigma / rho channel SIGNED.

    Both D_J columns because they can rank the same two configurations
    OPPOSITELY (shapefit/S152) -- the data covariance answers "is this the same
    covariance", the target one "does it give the same forecast", and only the
    second is what the labels carry.
    """
    import matplotlib.pyplot as plt
    arms = (("frozen", "-", "o", True), ("frozen+full", "--", "s", False)) \
        if axis == "cosmology" else (("rescaled", "-", "o", True),)
    # `dj_only` drops the worst-channel panels. They summarise many channels
    # into one number, which earns its place on the cosmology axis where six
    # tracers are overlaid -- but on the density axis a tracer carries one or
    # two sigmas and at most one rho, all of them already drawn individually in
    # the targets figure, so the summary would just restate it.
    titles = ["$D_J$   DATA covariance",
              "$D_J$   TARGET covariance — what the LABELS carry"]
    if not dj_only:
        titles += ["worst $\\sigma$ channel, SIGNED relative error",
                   "worst $\\rho$ channel, SIGNED relative error"]
    if dj_only:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    else:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()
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
        si, ri = an.channels(pts[0])
        for arm, ls, mk, fill in arms:
            kw = dict(color=c, ls=ls, marker=mk, fill=fill)
            _draw(axes[0], x, [0.0] + [p[arm]["dj_data"] for p in pts], **kw)
            _draw(axes[1], x, [0.0] + [p[arm]["dj_tgt"] for p in pts], **kw)
            if not dj_only:
                _draw(axes[2], x, [0.0] + [worst_signed(p, arm, "sigma", si)
                                           for p in pts], **kw)
                if ri:
                    _draw(axes[3], x, [0.0] + [worst_signed(p, arm, "rho", ri)
                                              for p in pts], **kw)
    axes[0].set_yscale("symlog", linthresh=1e-2)
    axes[1].set_yscale("symlog", linthresh=1e-4)
    for ax in axes[2:]:
        ax.axhline(0, c="0.4", lw=1)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
    handles = [plt.Line2D([], [], color=c, marker="o", ls="-",
                          label=f"{t}   $\\bar nP_0$={an.nbarp0[t]:g}")
               for t, c in an.colors.items() if points(data, t, axis)]
    handles += [plt.Line2D([], [], color="0.35", marker="o", ls="-",
                           label=ARM_LABELS.get(arms[0][0], arms[0][0]))]
    if len(arms) > 1:
        handles += [plt.Line2D([], [], color="0.35", marker="s", mfc="none",
                               ls="--",
                               label=ARM_LABELS.get(arms[1][0], arms[1][0]))]
    handles += [plt.Line2D([], [], color="0.5", marker=".", mfc="white",
                           ls="none", ms=6,
                           label="reference: exact zero, not measured")]
    axes[0].legend(handles=handles, fontsize=8.5, loc="upper left")
    what = ("frozen kernels vs kernels built at that $\\Omega_m$"
            if axis == "cosmology" else
            "the block rescale vs kernels built at that density")
    what = ("COSMOLOGY axis: " if axis == "cosmology" else "DENSITY axis: ") + what
    fig.suptitle(f"{what}  ({an.name} grid, $k_{{\\rm max}}$ = "
                 f"{an.fkc.KMAX_COV:.2f})\n{REFERENCE_NOTE[axis]}",
                 fontsize=12)
    # tight_layout reserves a title band sized for the tallest layout, which
    # leaves a wide gap on a single row of panels. Set it explicitly after.
    fig.tight_layout()
    fig.subplots_adjust(top=0.80 if dj_only else 0.90)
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
    if kind == "all":
        series = [("sigma", an.sigma_labels, an.sigma_colors),
                  ("rho", an.rho_labels, ("tab:orange", "tab:brown",
                                          "tab:olive", "tab:gray",
                                          "tab:blue", "tab:red"))]
    else:
        series = [(kind, an.sigma_labels if kind == "sigma" else an.rho_labels,
                   an.sigma_colors if kind == "sigma" else an.rho_colors)]
    ref = an.om_fid if axis == "cosmology" else 1.0
    for ax, t in zip(axes.ravel(), tracers):
        pts = points(data, t, axis)
        x = xs(an, pts, axis)
        si, ri = an.channels(pts[0])
        for key, labels, colors in series:
            idx = si if key == "sigma" else ri
            for i in idx:
                for arm, ls, mk, fill in arms:
                    y = [0.0] + [_rel(p[arm][key][i], p[f"{key}_true"][i])
                                 for p in pts]
                    _draw(ax, x, y, color=colors[i % len(colors)], ls=ls,
                          marker=mk, fill=fill, lw=1.5, ms=5,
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
        ax.legend(fontsize=7.5, ncol=2)
    for ax in axes.ravel()[len(tracers):]:
        ax.axis("off")
    what = ("COSMOLOGY axis: frozen kernels vs kernels built at that "
            "$\\Omega_m$" if axis == "cosmology" else
            "DENSITY axis: the block rescale vs kernels built at that density")
    sym = {"sigma": "$\\sigma$", "rho": "$\\rho$"}.get(
        kind, "$\\sigma$ and $\\rho$")
    arm_note = ("     solid = " + ARM_LABELS.get(arms[0][0], arms[0][0])
                + ", open = " + ARM_LABELS.get(arms[1][0], arms[1][0])
                if len(arms) > 1
                else "     " + ARM_LABELS.get(arms[0][0], arms[0][0]))
    fig.suptitle(f"{what}   ({an.name} grid)\n"
                 f"{sym} targets{arm_note}\n"
                 f"{REFERENCE_NOTE[axis]}", fontsize=11)
    nrow = int(np.ceil(len(tracers) / min(3, len(tracers))))
    fig.tight_layout()
    fig.subplots_adjust(top={1: 0.76, 2: 0.87}.get(nrow, 0.90))
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
