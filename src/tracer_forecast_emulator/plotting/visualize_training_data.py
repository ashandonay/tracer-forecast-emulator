"""Diagnostic triangle plots for a generated emulator training set.

Point it at a training-data directory and it writes, per tracer, one triangle
plot of the TARGETS, into a subdirectory of the dataset itself:

    <data_dir>/diagnostics_plots/{TRACER}.png

Pass --color-by-params to additionally write one triangle per input parameter,
every point coloured by that parameter and the 1D panels stacked by its quantile
groups:

    <data_dir>/diagnostics_plots/{TRACER}_{param}.png

so for the bao base config that adds three triangles per tracer, coloured by Om,
hrdrag and N_tracers respectively. Pass --inputs to also write a triangle of the
input parameters themselves:

    <data_dir>/diagnostics_plots/{TRACER}_inputs.png

Pass --sample-source to also plot each target against Om, colored by whether
the row's cosmology came from the cosmology-sample file or the uniform draw over
the prior box (generation records this per row as from_cosmo_samples), and by
each other cosmology input:

    <data_dir>/diagnostics_plots/{TRACER}_sample_source.png

WHY: generate_covar_data.py writes the .npz and prints its configuration, but
emits nothing you can look at. Every problem that cost real time this session was
a property of the LABELS, visible before any training: the top-0.1% variance
share jumping 1.2% -> 22.5% between config/v2 and v5 (which flipped the
target-transform decision), the target schema changing at v3, the Om-driven
no-detection corner, the low-Om region where sigma collapses, and the rho
asymptote at -0.41. Each was found afterwards with a one-off script. These plots
surface that class of thing at generation time.

Axes auto-scale per panel via plotting.scales.pick_scale, so multi-decade sigmas render log
and bounded quantities (rho) stay linear.

Usage:
    python visualize_training_data.py $SCRATCH/.../training_data/dr1/base/config/v5
    python visualize_training_data.py <dir> --split test --out /somewhere/else
"""
from __future__ import annotations

import argparse
import glob
import os

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np

# The repo root is the importable package (flat layout), so put it on the path
# to support both `python plotting/visualize_training_data.py <dir>` and
# `from plotting.visualize_training_data import plot_training_data`.
from tracer_forecast_emulator.plotting.scales import log_bins, pick_scale, set_log_or_symlog  # noqa: E402

DIAG_SUBDIR = "diagnostics_plots"


def describe_dataset(data_dir: str, tracer: str) -> str:
    """Label a dataset from its path: .../training_data/{release}/{cosmo}/{space}/{vN}."""
    parts = os.path.normpath(os.path.abspath(data_dir)).split(os.sep)
    bits = []
    if "training_data" in parts:
        tail = parts[parts.index("training_data") + 1:]
        names = ("dataset", "cosmo", "space", "data")
        for key, val in zip(names, tail):
            bits.append((key, val.upper() if key == "dataset" else val))
    if "training_data" in parts and parts.index("training_data") > 0:
        bits.insert(1, ("analysis", parts[parts.index("training_data") - 1].upper()))
    bits.append(("tracer", tracer))
    return ", ".join(f"{k}: {v}" for k, v in bits)


BLUE = "tab:blue"
OFF = "crimson"   # anything pushed to an axis edge because it is off-range
UNIFORM = "tab:orange"  # rows drawn uniformly over the prior box, not from the sample file


def _display_range(v, scale, k: float = 3.0, pad: float = 0.04):
    """Tukey fences (k*IQR past the quartiles) in the axis's OWN scale space,
    intersected with the data range so it can only ever tighten.

    Computing them in log space for a log axis is what makes one rule work for
    both kinds of target: a genuine multi-decade sigma tail has a wide IQR in
    log space and survives, while rho -- bounded, tight, linear -- has an IQR of
    ~0.02, so the handful of numerically-garbage values near -1.0 that would
    otherwise set the axis limits fall outside the fence.
    """
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 4 or k <= 0:
        return None
    if scale == "log":
        pos = v[v > 0]
        if pos.size < 4:
            return None
        w = np.log10(pos)
    else:
        w = v
    q1, q3 = np.quantile(w, [0.25, 0.75])
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr <= 0:
        return None
    lo_f, hi_f = q1 - k * iqr, q3 + k * iqr
    w_in = w[(w >= lo_f) & (w <= hi_f)]
    if w_in.size == 0:
        return None
    # Snug to what actually survives the fence -- the fence itself can sit well
    # outside the data and would otherwise leave a band of empty frame.
    lo, hi = float(w_in.min()), float(w_in.max())
    span = hi - lo
    if span <= 0:
        return None
    # ...then leave a margin only on a side that has off-range rows, so their
    # pile-up bin is its own visible sliver instead of merging into real data.
    if (w < lo_f).any():
        lo -= pad * span
    if (w > hi_f).any():
        hi += pad * span
    if scale == "log":
        lo, hi = 10.0 ** lo, 10.0 ** hi
    return lo, hi


def triangle(y, target_names, title, out_path, cvals=None, cname=None,
             min_decades: float = 2.0, panel: float = 3.5, n_cbins: int = 6,
             clip_iqr: float = 3.0, label: str = "targets"):
    """Triangle plot of the columns of `y` -- the TARGETS, or the inputs.

    `label` names the columns in the title ("targets", "inputs").

    Plain tab:blue by default. Pass cvals/cname to colour every point by an input
    parameter; the 1D panels then stack that parameter's equal-count quantile
    groups, so a bar's composition means the same thing as a point's colour.
    """
    n = len(target_names)
    colour = cvals is not None
    if colour:
        cvals = np.asarray(cvals, dtype=np.float64)
        # Colour on a log scale when the parameter itself spans decades, so the
        # colouring is not dominated by one end.
        clog = pick_scale(cvals, min_decades=min_decades) == "log"
        norm = (plt.matplotlib.colors.LogNorm(vmin=max(cvals.min(), 1e-30), vmax=cvals.max())
                if clog else
                plt.matplotlib.colors.Normalize(vmin=cvals.min(), vmax=cvals.max()))
        cmap = plt.get_cmap("viridis")
        # Discrete groups for the 1D panels: equal-count quantiles, each drawn in
        # the cmap colour of its own midpoint. Equal counts mean a segment that is
        # fat or thin in some target bin is signal, not sampling.
        qedges = np.unique(np.quantile(cvals, np.linspace(0, 1, n_cbins + 1)))
        cgroup = np.clip(np.digitize(cvals, qedges[1:-1]), 0, len(qedges) - 2)
        gmid = (np.sqrt(qedges[:-1] * qedges[1:]) if clog and qedges[0] > 0
                else 0.5 * (qedges[:-1] + qedges[1:]))
        gcolors = [cmap(norm(m)) for m in gmid]
        order = np.argsort(cvals)  # draw high values on top

    # One display range per target, shared by every panel that shows it, so the
    # x-limit of a column matches the y-limit of its row.
    scales = [pick_scale(y[:, i], min_decades=min_decades) for i in range(n)]
    rng = [_display_range(y[:, i], scales[i], k=clip_iqr) for i in range(n)]
    fig, axes = plt.subplots(n, n, figsize=(panel * n, panel * n), squeeze=False)
    mappable = None
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                vals = y[:, i]
                lo, hi = rng[i] if rng[i] is not None else (vals.min(), vals.max())
                inr = vals[(vals >= lo) & (vals <= hi)]
                use_log = scales[i] != "linear"
                bins = (log_bins(inr, min_decades=min_decades) if use_log
                        else np.linspace(lo, hi, 41))
                # Off-range rows are NOT dropped -- they pile into the edge bin,
                # which is then shaded red. The axis stays readable and the
                # failure is louder than it was when it set the limits.
                n_lo, n_hi = int((vals < lo).sum()), int((vals > hi).sum())
                vals_p = np.clip(vals, bins[0], bins[-1])
                if colour:
                    ax.hist([vals_p[cgroup == g] for g in range(len(gmid))], bins=bins,
                            stacked=True, color=gcolors, edgecolor="none")
                else:
                    ax.hist(vals_p, bins=bins, color=BLUE, edgecolor="none")
                for cnt, span in ((n_lo, (bins[0], bins[1])), (n_hi, (bins[-2], bins[-1]))):
                    if cnt:
                        ax.axvspan(*span, color=OFF, alpha=0.22, zorder=0)
                if n_lo or n_hi:
                    ax.set_title(f"{n_lo} below / {n_hi} above range",
                                 fontsize=9, color=OFF, pad=3)
                set_log_or_symlog(ax, "x", inr, min_decades=min_decades)
                if rng[i] is not None:
                    ax.set_xlim(lo, hi)
                ax.set_ylabel("Count" if j == 0 else "")
            else:
                xv, yv, xr, yr = y[:, j], y[:, i], rng[j], rng[i]
                ok = np.ones(len(y), dtype=bool)
                if xr is not None:
                    ok &= (xv >= xr[0]) & (xv <= xr[1])
                if yr is not None:
                    ok &= (yv >= yr[0]) & (yv <= yr[1])
                if colour:
                    sel = order[ok[order]]
                    mappable = ax.scatter(xv[sel], yv[sel], c=cvals[sel], s=5,
                                          cmap=cmap, norm=norm, alpha=0.85, linewidths=0)
                else:
                    ax.scatter(xv[ok], yv[ok], s=5, color=BLUE, alpha=0.5, linewidths=0)
                if not ok.all():
                    # Clamp to the frame and mark: a red x on the edge says "there
                    # are rows out here", without letting them set the scale.
                    ex = np.clip(xv[~ok], *xr) if xr is not None else xv[~ok]
                    ey = np.clip(yv[~ok], *yr) if yr is not None else yv[~ok]
                    ax.scatter(ex, ey, s=34, marker="x", color=OFF, linewidths=1.3,
                               zorder=5, clip_on=False)
                set_log_or_symlog(ax, "x", xv[ok], min_decades=min_decades)
                set_log_or_symlog(ax, "y", yv[ok], min_decades=min_decades)
                if xr is not None:
                    ax.set_xlim(*xr)
                if yr is not None:
                    ax.set_ylim(*yr)
            if i == n - 1:
                ax.set_xlabel(target_names[j], fontsize=11)
            if j == 0 and i != j:
                ax.set_ylabel(target_names[i], fontsize=11)
            ax.tick_params(labelsize=8)
            for lab in ax.get_xticklabels():
                lab.set_rotation(45)
    sub = f"{label} coloured by {cname}" if colour else label
    fig.suptitle(f"{title}\n{sub}  (n={len(y)})", fontsize=15, y=1.02, va="bottom")
    fig.tight_layout()
    if mappable is not None:
        cax = fig.add_axes([1.01, 0.10, 0.02, 0.8])
        cb = fig.colorbar(mappable, cax=cax)
        cb.set_label(cname, fontsize=13)
        # Tick the colorbar at the quantile edges, so its ticks name exactly the
        # groups stacked in the 1D panels.
        cb.set_ticks(list(qedges))
        cb.ax.set_yticklabels([f"{e:.3g}" for e in qedges], fontsize=9)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def sample_source_figure(x, y, param_names, target_names, from_samples, title, out_path,
                         min_decades: float = 2.0) -> None:
    """Each target against Om, colored by where each row's cosmology came from.

    Rows are the targets. The first column colors the points by sample source:
    the cosmology-sample file (``from_cosmo_samples`` = 1; a tempered posterior,
    so a dense band) or the uniform draw over the prior box (0; a sparse spread
    over the whole box). Each further column colors the same points by one other
    cosmology input, which shows what moves the sparse rows off the dense band.
    For bao, sigma goes as 1/hrdrag and the uniform draws mostly have large
    hrdrag, so on unscaled labels they sit below the band. Om is derived from
    omega_cdm, omega_b and h when it is not an input.
    """
    names = list(param_names)
    if "Om" in names:
        om, om_label = x[:, names.index("Om")], "Om"
    elif {"omega_cdm", "omega_b", "h"} <= set(names):
        h = x[:, names.index("h")]
        om = (x[:, names.index("omega_cdm")] + x[:, names.index("omega_b")]) / h**2
        om_label = "Om (derived)"
    else:
        raise ValueError(f"no Om among the inputs {names}, and no omega_cdm, omega_b, h to derive it")
    src = np.asarray(from_samples).astype(bool)
    others = [n for n in names if n not in ("Om", "N_tracers") and not n.startswith("tracer_")]
    ncol, nrow = 1 + len(others), len(target_names)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol + 1.0, 3.2 * nrow + 1.0),
                             squeeze=False, sharex=True)
    frac = float(src.mean())
    for r, t in enumerate(target_names):
        yv = y[:, r]
        ax = axes[r, 0]
        for m, color, label in ((src, BLUE, f"cosmology samples ({frac:.0%})"),
                                (~src, UNIFORM, f"uniform over the prior box ({1 - frac:.0%})")):
            ax.scatter(om[m], yv[m], s=2, color=color, linewidths=0, rasterized=True, label=label)
        ax.set_ylabel(t, fontsize=8)
        set_log_or_symlog(ax, "y", yv, min_decades)
        if r == 0:
            ax.set_title("sample source", fontsize=9)
            ax.legend(fontsize=7, markerscale=4, loc="best")
        for c, n in enumerate(others, start=1):
            ax = axes[r, c]
            ax.sharey(axes[r, 0])
            set_log_or_symlog(ax, "y", yv, min_decades)
            cv = x[:, names.index(n)]
            # A color scale spans the full range, not the bulk pick_scale measures:
            # log once an all-positive input covers more than a factor of 30.
            norm = (plt.matplotlib.colors.LogNorm(cv.min(), cv.max())
                    if cv.min() > 0 and cv.max() / cv.min() > 30 else None)
            sc = ax.scatter(om, yv, s=2, c=cv, cmap="viridis", norm=norm, linewidths=0,
                            rasterized=True)
            fig.colorbar(sc, ax=ax, label=n, fraction=0.05, pad=0.02)
            if r == 0:
                ax.set_title(f"colored by {n}", fontsize=9)
            ax.tick_params(labelleft=False)
    for ax in axes[-1]:
        ax.set_xlabel(om_label)
    fig.suptitle(f"{title}\ntargets vs Om by sample source (n={len(y)})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_training_data(data_dir: str, split: str = "train", out_dir: str | None = None,
                       min_decades: float = 2.0, color_by_params: bool = False,
                       clip_iqr: float = 3.0, inputs: bool = False,
                       sample_source: bool = False) -> list[str]:
    """Write a targets triangle per tracer, into ``<data_dir>/diagnostics_plots/``.

    The figures live inside the dataset so they travel with the .npz files they
    describe, but in their own subdirectory so the glob that discovers training
    data never sees them.

        {tracer}.png            plain
        {tracer}_{param}.png    coloured by that input parameter (color_by_params)
        {tracer}_inputs.png     the input parameters themselves (inputs)
        {tracer}_sample_source.png  targets vs Om by sample source (sample_source;
                                skipped for a split without from_cosmo_samples)
    """
    out_dir = out_dir or os.path.join(data_dir, DIAG_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(data_dir, f"*_{split}.npz")))
    if not files:
        raise FileNotFoundError(f"No *_{split}.npz in {data_dir}")
    written = []
    for f in files:
        tracer = os.path.basename(f)[: -len(f"_{split}.npz")]
        a = np.load(f, allow_pickle=True)
        x, y = a["x"].astype(np.float64), a["y"].astype(np.float64)
        pn, tn = list(a["param_names"]), list(a["target_names"])
        title = describe_dataset(data_dir, tracer) + f", split: {split}"
        print(f"  {tracer}: {len(y)} rows, targets {tn}, params {pn}")
        jobs = [(f"{tracer}.png", None, None)]
        if color_by_params:
            jobs += [(f"{tracer}_{p}.png", x[:, k], p) for k, p in enumerate(pn)]
        for name, cvals, cname in jobs:
            out = os.path.join(out_dir, name)
            triangle(y, tn, title, out, cvals=cvals, cname=cname,
                     min_decades=min_decades, clip_iqr=clip_iqr)
            written.append(out)
            print(f"    -> {name}")
        if inputs:
            out = os.path.join(out_dir, f"{tracer}_inputs.png")
            triangle(x, pn, title, out, min_decades=min_decades,
                     clip_iqr=clip_iqr, label="inputs")
            written.append(out)
            print(f"    -> {tracer}_inputs.png")
        if sample_source:
            if "from_cosmo_samples" not in a.files:
                print(f"    {tracer}: no from_cosmo_samples in this split; no sample-source figure")
            else:
                out = os.path.join(out_dir, f"{tracer}_sample_source.png")
                sample_source_figure(x, y, pn, tn, a["from_cosmo_samples"], title, out,
                                     min_decades=min_decades)
                written.append(out)
                print(f"    -> {tracer}_sample_source.png")
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", help="Directory holding {TRACER}_{train,test}.npz")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--out", default=None,
                    help=f"Where to write (default: <data_dir>/{DIAG_SUBDIR})")
    ap.add_argument("--color-by-params", action="store_true",
                    help="Also write one triangle per input parameter, coloured by it")
    ap.add_argument("--inputs", action="store_true",
                    help="Also write {TRACER}_inputs.png, a triangle of the input parameters")
    ap.add_argument("--sample-source", action="store_true",
                    help="Also write {TRACER}_sample_source.png: each target vs Om, colored "
                         "by sample source and by each other cosmology input")
    ap.add_argument("--iqr-clip", type=float, default=3.0, metavar="K",
                    help="Clip axes to K*IQR past the quartiles, in each axis's own "
                         "scale space; 0 disables (default 3)")
    ap.add_argument("--min-decades", type=float, default=2.0,
                    help="Span, in decades, before an axis switches to log/symlog (default 2)")
    args = ap.parse_args()
    paths = plot_training_data(args.data_dir, split=args.split, out_dir=args.out,
                               min_decades=args.min_decades,
                               color_by_params=args.color_by_params,
                               clip_iqr=args.iqr_clip, inputs=args.inputs,
                               sample_source=args.sample_source)
    print(f"\nWrote {len(paths)} figures.")


if __name__ == "__main__":
    main()
