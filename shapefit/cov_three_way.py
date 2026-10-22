"""Data covariance four ways: ours (unwindowed), ours+window (thecov),
DESI stat-only, DESI syst bundle.

`--check cov` has always printed a large caveat that its ratios are not
interpretable (§56): our analytic covariance is UNWINDOWED and nearly diagonal
(off/diag ~ 0.005) while DESI's is the covariance of a window-convolved
estimator (nearest-neighbour ~ 0.6), so dividing them element-wise divides two
different objects. §108 measured what the window is worth -- 1.8x to 3.9x on the
diagonal, monotonic in n̄P₀ -- using thecov's survey kernels.

Adding that third series is what makes the comparison like-for-like, because
thecov's covariance is window-convolved in the same sense DESI's is. This is the
first plot in the shapefit family where an ours-vs-DESI ratio means something.

All three sit on the identical grid: k = 0.0225..0.1975 in 36 bins, ells (0, 2),
72x72. The kernels are only valid on the grid they were built for, so the script
asserts rather than interpolates.

The theory going into the windowed covariance comes from
`window_factor_per_tracer._multipoles_and_slices`, which rebuilds the pipeline's
REPT prediction (§107 measured it as reproducing production to 0.4% after the
Kaiser mismatch was fixed). Our own covariance carries its own P internally, so
the two are not bit-identical -- a ~0.4% effect, well below the factors here.

Usage (from shapefit/, emulator env):
    python cov_three_way.py
    python cov_three_way.py --tracers LRG2 QSO --matrix-tracer QSO
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "bao"))
warnings.filterwarnings("ignore")

_ELLS = (0, 2)
# Kernel-grid kmin. Two bins below the fit range so thecov's miscounted
# first bin falls outside it (S110).
_KERNEL_KMIN = 0.01


def _corr(C):
    d = np.sqrt(np.clip(np.diag(C), 1e-300, None))
    return C / np.outer(d, d)


def _offdiag(C):
    R = _corr(C)
    return float(np.mean(np.abs(R[~np.eye(R.shape[0], dtype=bool)])))


def _nn_corr(C, nk):
    """Mean nearest-neighbour correlation WITHIN each ell block -- the number
    that separates a windowed covariance from an unwindowed one."""
    R = _corr(C)
    vals = []
    for b in range(len(_ELLS)):
        s = b * nk
        vals += [R[s + i, s + i + 1] for i in range(nk - 1)]
    return float(np.mean(vals))


def _gather(tracer, rotated, thetacut, theory, with_ssc=True):
    from tracer_forecast_emulator.shapefit import compare_to_desi as ctd
    from tracer_forecast_emulator.bao import window_factor_per_tracer as wf

    ours = ctd.our_forecast(tracer, theory=theory)
    k = ours["k"]
    grid = np.arange(*[wf._KLIM[0] + wf._KLIM[2] / 2, wf._KLIM[1], wf._KLIM[2]])
    if k.size != grid.size or not np.allclose(k, grid):
        raise SystemExit(
            f"{tracer}: forecast grid {k.size} bins ({k[0]:.4f}..{k[-1]:.4f}) "
            f"does not match the kernel grid {grid.size} bins "
            f"({grid[0]:.4f}..{grid[-1]:.4f}). The kernels are only valid on "
            f"the grid they were built for; recompute rather than interpolate.")

    path = ctd._cov_path(tracer, rotated, thetacut)
    if path is None:
        return None
    C_desi = ctd.read_desi_cov(path, ours["k_edges"])

    # Assemble through windowed_cov, NOT wf._thecov_cov. The latter calls
    # set_kbins on the FIT grid, which was right while the kernels were 36 bins
    # and is silently wrong now that they are 38: thecov would pair fit bin i
    # with kernel row i, i.e. k=0.0225 against the row for k=0.0125, offset by
    # the padding. Nothing errors -- the shapes still work.
    from tracer_forecast_emulator.bao import windowed_cov as wcov
    kern_kmin = _KERNEL_KMIN
    dk = wf._KLIM[2]
    k_ext = np.arange(kern_kmin + dk / 2, wf._KLIM[1], dk)
    P_ext, _, _ = wf._multipoles_and_slices(tracer, k_ext)
    C_win = wcov.windowed_gaussian_cov(
        tracer, P_ext, _ELLS, fit_kmin=wf._KLIM[0], kmax=wf._KLIM[1], dk=dk,
        kernel_kmin=kern_kmin)
    geom = wcov._load_geometry(tracer, 1.0, kern_kmin, wf._KLIM[0],
                               wf._KLIM[1], dk)

    # EACH SERIES AS PRODUCTION SHIPS IT, which is deliberately asymmetric:
    #   windowed_cov=False  ->  Gaussian + SSC   (legacy path, C_total)
    #   windowed_cov=True   ->  windowed Gaussian, NO SSC
    # §112: `_ssc_cov` is unwindowed, and against the 3.8x smaller windowed
    # Gaussian the same term is 35.7% where DESI implies at most ~6.8%. It is
    # dropped there and kept here.
    #
    # This is NOT the §111 bug, which compared C_total against a bare windowed
    # Gaussian while claiming they were like-for-like. They are not like-for-
    # like; they are what the two code paths actually produce, and that is the
    # honest thing to plot. --with-ssc adds it to the windowed series anyway,
    # which is the §112 diagnostic (it moves the data covariance 38% and the
    # targets 0.2%).
    C_ssc = ours["info"]["cov_components"].get("C_SSC")
    if with_ssc:
        if C_ssc is None or C_ssc.shape != C_win.shape:
            raise SystemExit(f"{tracer}: no usable C_SSC to add to the windowed "
                             f"covariance")
        C_win = C_win + C_ssc
    C_ours = ours["cov"]                        # C_total, as the legacy path ships

    # Fourth series: the covariance inside the FITTED likelihood bundle, which
    # carries the systematic covariance matrices DESI adds before fitting
    # (window-rotation marginalisation, HOD+PWE, imaging). `desi` above is the
    # bare statistical one; the two differ by 1.22-1.43 and only the bundle is
    # behind DESI's published sigmas (S114). Missing bundles are not fatal --
    # the series is simply absent for that tracer.
    # NB this is _FS_BUNDLES = likelihood_spectrum-poles-rotated_syst-hod_...,
    # the HOD systematic only. S123 measured the fuller
    # syst-rotation-hod-photo variant: up to 4.2x the stat diagonal against
    # 1.4-1.8x here, but <=2% in the compressed sigmas, because the extra piece
    # is rank 2 and the nuisance marginalisation absorbs it.
    C_bundle = None
    try:
        from tracer_forecast_emulator.shapefit.compare_to_desi import _FS_BUNDLES, read_desi_bundle
        bp = _FS_BUNDLES.get(tracer)
        if bp is not None:
            C_bundle = read_desi_bundle(bp, ours["k_edges"])["cov"]
    except (KeyError, OSError, ValueError) as exc:
        print(f"  [bundle] {tracer}: unavailable ({exc})")

    # Gaussian-only unwindowed, for the four-way panel. C_total carries SSC,
    # which the windowed series drops, and SSC is rank one with correlation
    # EXACTLY 1 between every pair of bins -- so on a covariance image it washes
    # the whole triangle and makes the unwindowed panel look more coupled than
    # the windowed one, which is the reverse of the truth (S112: the unwindowed
    # Gaussian has 1.4% of off-diagonal elements above |corr| 0.01, the total
    # has 52%).
    C_gauss = ours["info"]["cov_components"].get("C_gauss")

    return {"k": k, "ours": C_ours, "gauss": C_gauss, "win": C_win,
            "desi": C_desi, "bundle": C_bundle,
            "kernel_kmin": getattr(geom, "kmin", None), "with_ssc": with_ssc}


def _plot_diag(res, label, tag):
    import matplotlib.pyplot as plt
    from util import plots_dir

    n = len(res)
    fig, axes = plt.subplots(2, n, figsize=(3.7 * n, 6.6), squeeze=False)
    style = {"ours": ("-", "C0", "ours (no window)"),
             "win": ("-", "C2", "ours + thecov window"),
             "desi": ("--", "k", "DESI")}
    for i, (tracer, r) in enumerate(res.items()):
        k, nk = r["k"], r["k"].size
        ax = axes[0][i]
        for key, (ls, c, lab) in style.items():
            ax.plot(k, np.sqrt(np.diag(r[key])[:nk]), ls, color=c, lw=1.5,
                    label=lab if i == 0 else None)
        ax.set_yscale("log")
        ax.set_title(tracer)
        ax.set_xlabel(r"$k$ [$h$/Mpc]")
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_ylabel(r"$\sigma(P_0)$")
            ax.legend(fontsize=8)

        ax = axes[1][i]
        ax.plot(k, (np.diag(r["ours"]) / np.diag(r["desi"]))[:nk], "-",
                color="C0", lw=1.5, label="ours / DESI" if i == 0 else None)
        ax.plot(k, (np.diag(r["win"]) / np.diag(r["desi"]))[:nk], "-",
                color="C2", lw=1.5, label="windowed / DESI" if i == 0 else None)
        ax.axhline(1.0, color="k", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_xlabel(r"$k$ [$h$/Mpc]")
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_ylabel(r"diag ratio to DESI, $\ell=0$")
            ax.legend(fontsize=8)
    fig.suptitle("ShapeFit data covariance: unwindowed vs windowed vs DESI DR1 "
                 f"({label})")
    fig.tight_layout()
    out = plots_dir() / f"shapefit_cov_three_way_diag_{label}{tag}.png"
    fig.savefig(out, dpi=140)
    print(f"  wrote {out}")


def _plot_matrix(res, label, tag):
    """Correlation matrices, one ROW per tracer, three series across."""
    import matplotlib.pyplot as plt
    from util import plots_dir

    n = len(res)
    fig, axes = plt.subplots(n, 3, figsize=(12.5, 4.1 * n), squeeze=False)
    for row, (tracer, r) in enumerate(res.items()):
        nk = r["k"].size
        for ax, key, ttl in zip(axes[row], ("ours", "win", "desi"),
                                ("ours (no window)", "ours + thecov window",
                                 "DESI DR1")):
            im = ax.imshow(_corr(r[key]), cmap="seismic", vmin=-1, vmax=1,
                           origin="lower")
            ax.axhline(nk - 0.5, color="k", lw=0.6)
            ax.axvline(nk - 0.5, color="k", lw=0.6)
            ax.set_title(f"{tracer} — {ttl}\nmean|corr| {_offdiag(r[key]):.3f}, "
                         f"nn {_nn_corr(r[key], nk):+.3f}", fontsize=9)
            if row == n - 1:
                ax.set_xlabel(r"row ($\ell=0$ then $\ell=2$)")
    fig.colorbar(im, ax=axes, fraction=0.015, label="correlation")
    fig.suptitle("Data covariance correlation structure")
    out = plots_dir() / f"shapefit_cov_three_way_corr_{label}{tag}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"  wrote {out}")


_COV_SERIES_4 = (
    ("gauss",  "no window, Gaussian only"),
    ("win",    "thecov window"),
    ("desi",   "DESI DR1 (stat only)"),
    # `bundle` reads _FS_BUNDLES, which is the syst-HOD file specifically, NOT
    # DESI's full systematic stack. The syst-rotation-hod-photo variant is up to
    # 4.2x stat where this is 1.4-1.8x (S123). Label it for what it is: "syst
    # bundle" reads as though it were everything.
    ("bundle", "DESI DR1 (stat + HOD syst)"),
)


def _plot_cov4(res, label, tag):
    """The four data COVARIANCES side by side, one row per tracer, ONE colourbar.

    Correlation matrices (`_plot_matrix`) answer whether the window structure is
    right; this answers whether the AMPLITUDE is, which is the question the
    forecast comparison actually turns on -- our windowed Gaussian reproduces
    DESI's statistical covariance to 3% while sitting 30% under their published
    sigmas, and the difference between the two DESI panels here is exactly that
    systematic layer.

    The unwindowed panel is the GAUSSIAN, not C_total: SSC is dropped so all
    four panels carry the same kind of object. Our two are then Gaussian-only
    and directly comparable; DESI's two are mock covariances and contain SSC,
    non-Gaussian terms and (for the bundle) systematics, so columns 1-2 compare
    to each other, not element-wise to 3-4.

    Upper triangular, drawn with the diagonal running top-left to bottom-right:
    C is symmetric, so the lower half is redundant and its absence makes the
    diagonal easy to follow across panels.

    One SymLogNorm shared by all four, spanning the union of their values. A
    shared LINEAR scale would be useless -- the covariance runs over several
    decades in k -- and a per-panel scale would defeat the point, since the
    amplitude difference between panels is the thing being shown. Symlog rather
    than log because off-diagonal elements go negative.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    from util import plots_dir

    n = len(res)
    fig, axes = plt.subplots(n, 4, figsize=(16.5, 4.3 * n), squeeze=False)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")

    mats = {}
    for tracer, r in res.items():
        m = np.triu(np.ones_like(r["ours"], dtype=bool))
        for key, _ in _COV_SERIES_4:
            C = r.get(key)
            mats[(tracer, key)] = None if C is None else np.where(m, C, np.nan)

    finite = np.concatenate([np.abs(v[np.isfinite(v)]).ravel()
                             for v in mats.values() if v is not None])
    vmax = float(np.nanmax(finite))
    # linthresh at the smallest decade that still carries structure rather than
    # the true minimum, which is set by near-zero far-off-diagonal elements and
    # would spend the whole colour range on noise. Floored at vmax/1e6: a tiny
    # linthresh crushes the whole symlog transition into a sliver next to zero
    # and the tick labels there pile on top of each other.
    linthresh = max(float(np.nanpercentile(finite[finite > 0], 5)), vmax / 1e6)
    # Snap DOWN to an even power of ten so the linear region ends exactly on a
    # tick. Without this the first tick is the next even decade ABOVE linthresh
    # -- a linthresh of ~3e2 pushes the first label to 10^4 and the 10^2 decade
    # disappears into the linear region unmarked.
    linthresh = 10.0 ** (2 * np.floor(np.log10(linthresh) / 2))
    norm = SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax, base=10)

    # Explicit ticks every SECOND decade (10^2, 10^4, ...). The default
    # SymmetricalLogLocator marks every decade including those inside the linear
    # region, which is where the labels overlap. Anchored to even exponents so
    # the set is the same whatever linthresh comes out at.
    lo = int(np.ceil(np.log10(linthresh)))
    hi = int(np.floor(np.log10(vmax)))
    lo += lo % 2                                   # first EVEN exponent >= lo
    pos = [10.0 ** e for e in range(lo, hi + 1, 2)]
    cticks = [-v for v in reversed(pos)] + [0.0] + pos

    im = None
    for row, (tracer, r) in enumerate(res.items()):
        nk = r["k"].size
        for ax, (key, ttl) in zip(axes[row], _COV_SERIES_4):
            M = mats[(tracer, key)]
            if M is None:
                ax.set_axis_off()
                ax.set_title(f"{tracer} — {ttl}\n(unavailable)", fontsize=9)
                continue
            # origin='upper': the diagonal runs top-left to bottom-right, the
            # way a matrix is written. `_plot_matrix` above uses 'lower' and is
            # left alone -- changing it would silently reorient plots already
            # in the record.
            im = ax.imshow(M, cmap=cmap, norm=norm, origin="upper")
            ax.axhline(nk - 0.5, color="k", lw=0.6)
            ax.axvline(nk - 0.5, color="k", lw=0.6)
            med = float(np.median(np.diag(r[key])[:nk]))
            ax.set_title(f"{tracer} — {ttl}\nmedian diag($\\ell$=0) {med:.3g}",
                         fontsize=9)
            if row == n - 1:
                ax.set_xlabel(r"row ($\ell=0$ then $\ell=2$)")
    if im is not None:
        cb = fig.colorbar(im, ax=axes, fraction=0.013, ticks=cticks,
                          label=r"covariance  [$(\mathrm{Mpc}/h)^6$], symlog")
        cb.ax.set_yticklabels(
            ["0" if v == 0 else
             ("$-10^{%d}$" if v < 0 else "$10^{%d}$") % round(np.log10(abs(v)))
             for v in cticks])
    fig.suptitle("Data covariance, four ways — shared scale")
    out = plots_dir() / f"shapefit_cov_four_way_{label}{tag}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"  wrote {out}")


def _plot_targets(res, label, tag, theory="rept"):
    """The 4x4 TARGET covariance the emulator learns, same three series.

    The reference here is DESI's COVARIANCE pushed through our Fisher, not
    DESI's published posterior (which is what comparison_plots.plot_covar_matrix
    shows). For judging a covariance change the published posterior is the wrong
    control -- it carries their theory, their nuisances and an MCMC rather than a
    Fisher -- so the two plots answer different questions and both are wanted.
    """
    import matplotlib.pyplot as plt
    from tracer_forecast_emulator.shapefit import compare_to_desi as ctd
    from util import plots_dir

    names = ["sigma_qiso", "sigma_qap", "sigma_f_sigmar", "sigma_m"]
    lab = [r"$q_{\rm iso}$", r"$q_{\rm ap}$", r"$f\sigma_r$", r"$m$"]
    n = len(res)
    fig, axes = plt.subplots(n, 3, figsize=(11.5, 3.7 * n), squeeze=False)
    for row, (tracer, r) in enumerate(res.items()):
        from tracer_forecast_emulator.shapefit import fourier_space as fs
        cols = {}
        for key in ("ours", "win", "desi"):
            info = ctd.our_forecast(tracer, cov_override=r[key], theory=theory)
            C4 = fs._sf_fisher_reduction(info["info"])
            s = info["targets"]
            cols[key] = (C4, [s[nm] for nm in names])
        for ax, key, ttl in zip(axes[row], ("ours", "win", "desi"),
                                ("ours (no window)", "ours + thecov window",
                                 "DESI covariance")):
            C4, sig = cols[key]
            d = np.sqrt(np.clip(np.diag(C4), 1e-300, None))
            R = C4 / np.outer(d, d)
            im = ax.imshow(R, cmap="seismic", vmin=-1, vmax=1, origin="lower")
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, f"{R[i, j]:+.2f}", ha="center", va="center",
                            fontsize=8,
                            color="white" if abs(R[i, j]) > 0.55 else "black")
            ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9)
            ax.set_yticks(range(4)); ax.set_yticklabels(lab, fontsize=9)
            rel = "" if key == "desi" else "  (/DESI " + " ".join(
                f"{a/b:.2f}" for a, b in zip(sig, cols["desi"][1])) + ")"
            ax.set_title(f"{tracer} — {ttl}\n" +
                         "  ".join(f"{v:.4f}" for v in sig) + rel, fontsize=8)
    fig.colorbar(im, ax=axes, fraction=0.015, label="correlation")
    fig.suptitle("Target covariance (qiso, qap, f_sigmar, m) after marginalisation")
    out = plots_dir() / f"shapefit_targetcov_three_way_{label}{tag}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"  wrote {out}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracers", nargs="+",
                   default=["BGS", "LRG1", "LRG2", "LRG3", "ELG2", "QSO"])
    p.add_argument("--matrix-tracer", default="LRG2")
    p.add_argument("--rotated", action="store_true")
    p.add_argument("--thetacut", action="store_true")
    p.add_argument("--theory", default="rept")
    # Default ON: C_total is what enters the likelihood, so that is the
    # honest comparison. --no-ssc isolates the Gaussian/window piece.
    p.add_argument("--with-ssc", action="store_true",
                   help="also add our (unwindowed) SSC to the WINDOWED series. "
                        "Off by default because production does not -- §112. "
                        "The diagnostic, not the shipped configuration.")
    args = p.parse_args()

    from tracer_forecast_emulator.shapefit import compare_to_desi as ctd
    from util import subset_tag

    label = ("rotated+thetacut" if args.rotated
             else ("thetacut" if args.thetacut else "plain")).replace("+", "_")
    label += "_winssc" if args.with_ssc else ""

    res = {}
    print(f"{'tracer':>7s} {'ours/DESI':>10s} {'win/DESI':>9s} "
          f"{'|corr| ours':>12s} {'win':>7s} {'DESI':>7s} "
          f"{'nn ours':>8s} {'win':>7s} {'DESI':>7s}")
    for t in args.tracers:
        r = _gather(t, args.rotated, args.thetacut, args.theory,
                    with_ssc=args.with_ssc)
        if r is None:
            print(f"{t:>7s}   no DESI covariance file")
            continue
        res[t] = r
        nk = r["k"].size
        ro = np.median((np.diag(r["ours"]) / np.diag(r["desi"]))[:nk])
        rw = np.median((np.diag(r["win"]) / np.diag(r["desi"]))[:nk])
        print(f"{t:>7s} {ro:>10.3f} {rw:>9.3f} "
              f"{_offdiag(r['ours']):>12.3f} {_offdiag(r['win']):>7.3f} "
              f"{_offdiag(r['desi']):>7.3f} "
              f"{_nn_corr(r['ours'], nk):>8.3f} {_nn_corr(r['win'], nk):>7.3f} "
              f"{_nn_corr(r['desi'], nk):>7.3f}", flush=True)

    if res:
        tag = subset_tag(list(res), ctd.TRACERS_ALL)
        _plot_diag(res, label, tag)
        _plot_matrix(res, label, tag)
        _plot_cov4(res, label, tag)
        _plot_targets(res, label, tag, theory=args.theory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
