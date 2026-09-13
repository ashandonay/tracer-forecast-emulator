"""σ/ρ vs N_tracers at the DESI fiducial, via the real emulator generator path.

Replaces the analysis-local one-offs (`bao/plot_nz_cov_scaling.py`,
`shapefit/plot_ntracers_dependence.py`'s fiducial arm) with one CLI that cannot
drift from what training / eval score against: every point is
``util.get_pipeline(analysis, quantity, tracer).ground_truth_fn(sample)`` at
``util.fiducial_sample(analysis)`` with only ``N_tracers`` swept.

Spaces map to the training-data quantity segment:

  bao       config | fourier | covar
            (config = Grieb ξ; fourier = windowed thecov; covar = unwindowed P(k))
  shapefit  fourier | covar
            (both resolve to quantity ``covar``; the generator's windowed default.
             shapefit has no config-space arm.)

x is N / N_DR1 (``util.ntracers``) so every tracer shares one axis and the DR1
anchor sits at 1. The N grid is ``geomspace`` over each tracer's
``ntracers_range`` box.

Usage (emulator env, LD_LIBRARY_PATH set — see plotting/README.md):

    python plotting/check_nz_scaling.py --analysis bao --space fourier
    python plotting/check_nz_scaling.py --analysis bao --space config --tracers LRG2
    python plotting/check_nz_scaling.py --analysis shapefit --space fourier --n-points 9
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util import (  # noqa: E402
    fiducial_sample,
    get_pipeline,
    ntracers,
    ntracers_range,
    plots_dir,
    subset_tag,
    tracers_for,
)

DISPLAY = {"LRG3_ELG1": "LRG3+ELG1", "Lya_QSO": "Lya QSO"}

# Opt-in via --matched-ylim: shared y ranges so bao config vs fourier panels
# line up for a visual comparison (not the default autoscale).
_MATCHED_YLIM = {
    "BGS": (0.0, 0.3),
    "LRG1": (0.0, 1.1),
    "LRG2": (0.0, 0.8),
    "LRG3_ELG1": (0.0, 0.5),
    "ELG2": (0.1, 1.2),
    "QSO": (0.2, 1.5),
}

# Component colours for bao σ panels (same as bao/plot_nz_cov_scaling.py).
_SIGMA_COLOR = {
    "sigma_DH_over_rd": "tab:blue",
    "sigma_DM_over_rd": "tab:orange",
    "sigma_DV_over_rd": "tab:green",
    "sigma_qiso": "tab:blue",
    "sigma_qap": "tab:orange",
    "sigma_f_sigmar": "tab:green",
    "sigma_m": "tab:red",
}
_SIGMA_LABEL = {
    "sigma_DH_over_rd": r"$\sigma(D_H/r_d)$",
    "sigma_DM_over_rd": r"$\sigma(D_M/r_d)$",
    "sigma_DV_over_rd": r"$\sigma(D_V/r_d)$",
    "sigma_qiso": r"$\sigma(q_{\rm iso})$",
    "sigma_qap": r"$\sigma(q_{\rm AP})$",
    "sigma_f_sigmar": r"$\sigma(f\sigma_r)$",
    "sigma_m": r"$\sigma(m)$",
}


def _label(tracer: str) -> str:
    return DISPLAY.get(tracer, tracer)


def resolve_quantity(analysis: str, space: str) -> str:
    """Map CLI ``--space`` onto ``get_pipeline``'s quantity name."""
    space = space.strip().lower()
    if analysis == "bao":
        if space not in ("config", "fourier", "covar"):
            raise ValueError(
                f"bao --space must be config|fourier|covar; got {space!r}"
            )
        return space
    if analysis == "shapefit":
        if space == "config":
            raise ValueError(
                "shapefit has no config-space forecast; use --space fourier "
                "(or covar — both resolve to the windowed covar generator)."
            )
        if space in ("fourier", "covar"):
            return "covar"
        raise ValueError(
            f"shapefit --space must be fourier|covar; got {space!r}"
        )
    raise ValueError(f"Unknown analysis: {analysis!r}")


def _eval_point(task):
    """(analysis, quantity, tracer, sample) -> (tracer, N, {target: float})."""
    analysis, quantity, tracer, sample = task
    _priors, target_names, ground_truth_fn, setup = get_pipeline(
        analysis, quantity, tracer_bin=tracer
    )
    try:
        out = ground_truth_fn(setup, sample)
        vals = {n: float(out[n]) for n in target_names}
    except Exception as exc:  # noqa: BLE001
        print(f"  FAILED {tracer} N={sample['N_tracers']:.4g}: {exc}",
              file=sys.stderr)
        vals = {n: float("nan") for n in target_names}
    return tracer, float(sample["N_tracers"]), vals


def sweep(
    analysis: str,
    quantity: str,
    tracers: list[str],
    n_points: int,
    workers: int,
) -> tuple[dict, list[str]]:
    """``{tracer: (N_abs, y[n_points, n_targets])}`` at fixed fiducial cosmo."""
    fid = fiducial_sample(analysis)
    # Probe target schema once (iso vs aniso bao bins differ).
    _p, target_names, _fn, _s = get_pipeline(
        analysis, quantity, tracer_bin=tracers[0]
    )
    tasks = []
    for tracer in tracers:
        lo, hi = ntracers_range(tracer, "dr1")
        for N in np.geomspace(lo, hi, n_points):
            sample = dict(fid)
            sample["N_tracers"] = float(N)
            tasks.append((analysis, quantity, tracer, sample))

    print(
        f"Fiducial N_tracers sweep: {analysis}/{quantity}, "
        f"{len(tasks)} forecasts"
        + (f" on {workers} workers" if workers > 1 else " (serial)")
    )
    if workers <= 1:
        results = [_eval_point(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        # Covar/likelihood builds leak; recycle often (same reason as
        # generate_covar_data --maxtasksperchild).
        with ctx.Pool(workers, maxtasksperchild=8) as pool:
            results = pool.map(_eval_point, tasks, chunksize=1)

    # Target names can differ per tracer (bao iso vs aniso); store per-tracer.
    out: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}
    for tracer in tracers:
        rows = [r for r in results if r[0] == tracer]
        rows.sort(key=lambda r: r[1])
        names = list(rows[0][2].keys()) if rows else list(target_names)
        N = np.array([r[1] for r in rows], dtype=np.float64)
        y = np.array([[r[2][n] for n in names] for r in rows], dtype=np.float64)
        out[tracer] = (N, y, names)
    return out, list(target_names)


def _curve_with_guides(ax, x, y, color, label, show_guides: bool):
    """Solid σ(N) plus faint 1/√N (dotted) and 1/N (long-dash) guides."""
    ax.plot(x, y, color=color, lw=1.8, label=label)
    if show_guides and len(x) >= 2 and y[0] > 0:
        ax.plot(x, y[0] * np.sqrt(x[0] / x), color=color, lw=1.0, ls=":", alpha=0.5)
        ax.plot(x, y[0] * (x[0] / x), color=color, lw=1.0, ls=(0, (6, 2)), alpha=0.5)


def plot_sweep(
    sweep_data: dict,
    analysis: str,
    space: str,
    quantity: str,
    out_path: Path,
    show_guides: bool = True,
    tracer_order: list[str] | None = None,
    matched_ylim: bool = False,
) -> Path:
    """One panel per tracer (2×3 for six bins); σ curves coloured by component."""
    tracers = list(tracer_order) if tracer_order is not None else list(sweep_data)
    tracers = [t for t in tracers if t in sweep_data]
    if not tracers:
        raise RuntimeError("sweep produced no tracers")

    # Prefer 2×3 when we have six tracers (the usual bao/shapefit set); otherwise
    # pick a wide layout that stays close to that aspect.
    n = len(tracers)
    if n <= 3:
        nrows, ncols = 1, n
    elif n <= 6:
        nrows, ncols = 2, 3
    else:
        ncols = 3
        nrows = int(math.ceil(n / ncols))

    # Extra bottom strip for the shared legend — top legends fight ax titles
    # even with generous subplots_adjust / constrained_layout "outside".
    fig_h = 3.4 * nrows + 1.15
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, fig_h), squeeze=False,
    )
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.set_visible(False)

    seen_sigma: list[str] = []
    for ax, tracer in zip(flat, tracers):
        N_abs, y, names = sweep_data[tracer]
        N_fid = float(ntracers(tracer, "dr1"))
        x = N_abs / N_fid
        for name in names:
            if not name.startswith("sigma_"):
                continue  # ρ is nearly flat in N; the reference figure is σ-only
            col = names.index(name)
            yy = y[:, col]
            ok = np.isfinite(yy) & np.isfinite(x) & (x > 0)
            if not ok.any():
                continue
            color = _SIGMA_COLOR.get(name, "0.35")
            label = _SIGMA_LABEL.get(name, name)
            _curve_with_guides(ax, x[ok], yy[ok], color, label, show_guides)
            if name not in seen_sigma:
                seen_sigma.append(name)
        ax.set_title(_label(tracer), fontsize=12)
        ax.set_xlabel(r"$N_{\rm tracers} / N_{\rm DR1}$")
        ax.grid(alpha=0.25, ls="--", lw=0.6)
        if matched_ylim and tracer in _MATCHED_YLIM:
            ax.set_ylim(*_MATCHED_YLIM[tracer])

    handles = [
        Line2D([0], [0], color=_SIGMA_COLOR.get(n, "0.35"), lw=1.8,
               label=_SIGMA_LABEL.get(n, n))
        for n in seen_sigma
    ]
    if show_guides:
        handles.extend([
            Line2D([0], [0], color="0.4", lw=1.0, ls=":",
                   label=r"$\propto 1/\sqrt{N_{\rm tracers}}$"),
            Line2D([0], [0], color="0.4", lw=1.0, ls=(0, (6, 2)),
                   label=r"$\propto 1/N_{\rm tracers}$"),
        ])
    fig.subplots_adjust(
        left=0.06, right=0.99, bottom=0.14, top=0.90,
        hspace=0.38, wspace=0.28,
    )
    fig.suptitle(
        f"{analysis} / {space} (quantity={quantity}): "
        f"per-tracer σ vs $N_{{\\rm tracers}}$ at fiducial cosmology",
        fontsize=13, y=0.97,
    )
    fig.legend(
        handles=handles, loc="lower center", ncol=min(len(handles), 5),
        bbox_to_anchor=(0.5, 0.02), fontsize=10, frameon=False,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # No bbox_inches='tight': it would collapse the reserved legend strip.
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--analysis", required=True, choices=["bao", "shapefit"])
    p.add_argument(
        "--space", required=True,
        help="Forecast space: bao={config,fourier,covar}; "
             "shapefit={fourier,covar} (both -> windowed covar).",
    )
    p.add_argument(
        "--tracers", nargs="+", default=None,
        help="Subset of tracers (default: all bins for this analysis).",
    )
    p.add_argument("--n-points", type=int, default=9,
                   help="geomspace points per tracer across ntracers_range.")
    p.add_argument("--workers", type=int, default=1,
                   help="Parallel spawn workers (1 = serial).")
    p.add_argument("--no-guides", action="store_true",
                   help="Omit the per-curve 1/sqrt(N) guides on sigma panels.")
    p.add_argument(
        "--matched-ylim", action="store_true",
        help="Use fixed per-tracer y ranges (bao config↔fourier comparison).",
    )
    p.add_argument(
        "--out", type=Path, default=None,
        help="Output PNG (default: plots_dir()/"
             "{analysis}_{space}_ntracers_scaling[_{subset}].png).",
    )
    args = p.parse_args(argv)

    quantity = resolve_quantity(args.analysis, args.space)
    from util import get_tracer_config

    tracers = list(args.tracers) if args.tracers else tracers_for(args.analysis)
    usable = []
    for t in tracers:
        try:
            get_tracer_config(t, analysis=args.analysis, data_release="dr1")
            usable.append(t)
        except ValueError as exc:
            print(f"skip {t}: {exc}", file=sys.stderr)
    if not usable:
        raise SystemExit("No usable tracers.")
    tracers = usable

    all_tracers = tracers_for(args.analysis)
    tag = subset_tag(tracers, all_tracers)
    out = args.out or (
        plots_dir()
        / f"{args.analysis}_{args.space}_ntracers_scaling{tag}.png"
    )

    data, _ = sweep(
        args.analysis, quantity, tracers, args.n_points, args.workers,
    )
    plot_sweep(
        data, args.analysis, args.space, quantity, out,
        show_guides=not args.no_guides,
        tracer_order=tracers,
        matched_ylim=args.matched_ylim,
    )

    # Compact numeric summary for sigma targets of the first name set.
    print("\n  sigma left→right edge (ratio vs 1/sqrt(N) expectation):")
    for tracer, (N, y, names) in data.items():
        sig_idx = [i for i, n in enumerate(names) if n.startswith("sigma_")]
        if not sig_idx or len(N) < 2:
            continue
        expect = float(np.sqrt(N[-1] / N[0]))
        bits = []
        for i in sig_idx:
            a, b = float(y[0, i]), float(y[-1, i])
            if not (np.isfinite(a) and np.isfinite(b) and b > 0):
                continue
            bits.append(f"{names[i]} {a:.4g}→{b:.4g} ({a/b:.2f}x)")
        if bits:
            print(f"    {_label(tracer):>10s}  " + "; ".join(bits)
                  + f"  [1/sqrt(N)={expect:.2f}x]")


if __name__ == "__main__":
    main()
